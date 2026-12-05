"""The input variants of `staticlm_research.input_variants`: learned rows of other widths, or for some tokens only."""

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn.functional as F
from huggingface_hub.errors import StrictDataclassClassValidationError

from staticlm.cli.arguments import TokenizeArguments
from staticlm.cli.tokenize import tokenize
from staticlm.models.static_lm.configuration_static_lm import StaticLMConfig
from staticlm.models.static_lm.modeling_static_lm import INPUT_EMBEDDINGS, StaticLMForCausalLM
from staticlm_research import input_variants
from staticlm_research.export import parameters_by_part
from staticlm_research.input_variants import INPUT_VARIANTS, PartlyLearnedInput
from staticlm_research.train import main
from tests.cli.conftest import Parse
from tests.text_configs import small_gpt2_overrides

V, D, H = 40, 8, 16
SUBSETS = {'row_lt_0.5': [2, 3, 9], 'row_lt_0.9': [2, 3, 9, 20, 31], 'top_1000': [0, 2, 5, 6, 7]}
"""Stand-ins for the subsets of `input_subsets.json`, whose token ids are those of potion-base-8M's 29,528 tokens."""
RECORD = {'static_model': 'tiny', 'vocab_size': V, 'subsets': SUBSETS}


def _learned_tokens(name: str) -> list[int]:
    """The tokens that have a learned row under the variant `name`."""
    if name == 'static_small_row_ge_0.5':
        return sorted(set(range(V)) - set(SUBSETS['row_lt_0.5']))
    subset = name.removeprefix('static_small_')
    return SUBSETS[subset] if subset in SUBSETS else list(range(V))


@pytest.fixture
def registry() -> Iterator[None]:
    """Leave `INPUT_EMBEDDINGS` as it was, also after a test that registers the variants."""
    saved = dict(INPUT_EMBEDDINGS)
    yield
    INPUT_EMBEDDINGS.clear()
    INPUT_EMBEDDINGS.update(saved)


@pytest.fixture
def registered(registry: None, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(input_variants, '_subsets', lambda: RECORD)
    input_variants.register()


def _model(name: str, table: torch.Tensor | None = None) -> StaticLMForCausalLM:
    torch.manual_seed(0)
    config = StaticLMConfig(
        vocab_size=V,
        embedding_size=D,
        input_embedding=name,
        text_config={
            'model_type': 'llama',
            'hidden_size': H,
            'num_hidden_layers': 1,
            'num_attention_heads': 2,
            'num_key_value_heads': 1,
            'intermediate_size': 32,
            'max_position_embeddings': 8,
            'attention_dropout': 0.0,
            'vocab_size': 1,
            'bos_token_id': None,
            'eos_token_id': None,
        },
    )
    return StaticLMForCausalLM(config, torch.randn(V, D) if table is None else table).eval()


def _input(model: StaticLMForCausalLM) -> PartlyLearnedInput:
    embedding = model.model.input_embedding
    assert isinstance(embedding, PartlyLearnedInput)
    return embedding


CONTROLS = ('static_small_trained', 'small_only_norm', 'static_norm')
"""The inputs of the scaling paper's controls."""
NGRAM = ('static_small_ngram', 'static_small_ngram_frozen')
"""The N-gram inputs of the round-3 pilot, tested in test_arch3.py."""
RWKV8 = ('static_rosa', 'static_rosa_learned', 'static_ids')
"""The RWKV-8 inputs, tested in test_rwkv8.py; the others are `PartlyLearnedInput`s."""
PARTLY_LEARNED = sorted(set(INPUT_VARIANTS) - set(CONTROLS) - set(NGRAM) - set(RWKV8))


@pytest.mark.usefixtures('registered')
@pytest.mark.parametrize('name', PARTLY_LEARNED)
def test_each_variant_projects_the_static_row_and_its_learned_row_or_zeros(name: str) -> None:
    model = _model(name)
    embedding = _input(model)
    table = model.model.input_table
    assert table is not None
    learned = _learned_tokens(name)
    ids = torch.arange(V)[None]

    with torch.no_grad():
        inputs = embedding(ids, table)[0]
        logits = model(ids[:, :8]).logits

    width = embedding.small.embedding_dim
    rows = torch.zeros(V, width)
    rows[learned] = embedding.small.weight
    by_hand = F.linear(torch.cat([table, rows], dim=-1), embedding.proj.weight, embedding.proj.bias)
    torch.testing.assert_close(inputs, by_hand)
    assert logits.shape == (1, 8, V)
    assert embedding.small.num_embeddings == len(learned)


@pytest.mark.usefixtures('registered')
@pytest.mark.parametrize(('name', 'width'), [('static_small16', 16), ('static_small32', 32), ('static_small128', 128)])
def test_widths_store_a_row_of_that_width_for_every_token(name: str, width: int) -> None:
    assert _input(_model(name)).small.weight.shape == (V, width)


@pytest.mark.usefixtures('registered')
@pytest.mark.parametrize('name', ['static_small_row_lt_0.5', 'static_small_top_1000', 'static_small_row_ge_0.5'])
def test_tokens_without_a_learned_row_get_no_gradient_and_no_learned_input(name: str) -> None:
    model = _model(name).train()
    embedding = _input(model)
    others = torch.tensor(sorted(set(range(V)) - set(_learned_tokens(name))))[:8][None]

    model(others, labels=others).loss.backward()
    with torch.no_grad():
        before = embedding(others, model.model.input_table)
        embedding.small.weight.add_(1.0)
        after = embedding(others, model.model.input_table)

    assert embedding.small.weight.grad is not None
    assert torch.count_nonzero(embedding.small.weight.grad) == 0
    torch.testing.assert_close(before, after, rtol=0, atol=0)


@pytest.mark.usefixtures('registered')
@pytest.mark.parametrize('name', ['static_small_row_lt_0.5', 'static_small_row_ge_0.5'])
def test_a_subset_trains_only_its_rows(name: str) -> None:
    full = _model('static_small').num_parameters(only_trainable=True)
    assert _model(name).num_parameters(only_trainable=True) == full - (V - len(_learned_tokens(name))) * 64


@pytest.mark.usefixtures('registered')
@pytest.mark.parametrize('name', ['static_small32', 'static_small_top_1000'])
def test_a_saved_variant_reloads_from_its_directory(name: str, tmp_path: Path) -> None:
    model = _model(name)
    model.save_pretrained(tmp_path)
    ids = torch.arange(8)[None]

    reloaded = StaticLMForCausalLM.from_pretrained(tmp_path).eval()

    with torch.no_grad():
        torch.testing.assert_close(reloaded(ids).logits, model(ids).logits)


@pytest.mark.usefixtures('registered')
def test_the_saved_model_keeps_its_subset_whatever_the_package_file_now_holds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = _model('static_small_top_1000')
    model.save_pretrained(tmp_path)
    monkeypatch.setattr(input_variants, '_subsets', lambda: RECORD | {'subsets': {'top_1000': [30, 31, 32, 33, 34]}})

    reloaded = StaticLMForCausalLM.from_pretrained(tmp_path)

    slot, saved = _input(reloaded).slot, _input(model).slot
    assert slot is not None and saved is not None
    assert torch.equal(slot, saved)
    assert slot[[0, 2, 5, 6, 7]].tolist() == [0, 1, 2, 3, 4]


@pytest.mark.parametrize('vocab_size', [29528, V - 10])
def test_subsets_of_another_vocabulary_are_refused(
    vocab_size: int, registry: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A larger vocabulary as well as a smaller one: its ids would name other tokens."""
    monkeypatch.setattr(input_variants, '_subsets', lambda: RECORD | {'vocab_size': vocab_size})
    input_variants.register()
    with pytest.raises(ValueError, match=f'token ids of tiny \\({vocab_size} tokens\\), not of a vocabulary of {V}'):
        _model('static_small_row_ge_0.5')


def test_the_package_subsets_are_those_of_potion_base_8m() -> None:
    record = input_variants._subsets()
    assert (record['static_model'], record['vocab_size']) == ('minishlab/potion-base-8M', 29528)
    subsets = record['subsets']
    assert len(subsets['row_lt_0.5']) == 347
    assert len(subsets['top_1000']) == 1000
    assert set(subsets['row_lt_0.5']) < set(subsets['row_lt_0.9'])
    assert all(max(ids) < 29528 for ids in subsets.values())


def test_register_adds_the_variants_to_staticlm_inputs(registry: None) -> None:
    with pytest.raises(StrictDataclassClassValidationError, match='input_embedding must be one of'):
        StaticLMConfig(input_embedding='static_small16')

    input_variants.register()

    assert StaticLMConfig(input_embedding='static_small16').input_embedding == 'static_small16'
    assert INPUT_VARIANTS.items() <= INPUT_EMBEDDINGS.items()


def _train_variant(
    train_config: dict[str, Any], parse: Parse, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Path:
    """Train `static_small_row_lt_0.5` for two steps through `python -m staticlm_research.train`, which registers
    the variants itself, and return the saved model's directory."""
    for key in ('custom_lr_scheduler', 'decay_all_parameters'):
        train_config.pop(key)
    train_config.update(
        model_type='static_lm',
        config_overrides='input_embedding=static_small_row_lt_0.5,output_embedding=learned',
        text_config_overrides=small_gpt2_overrides(n_embd=32, n_positions=8),
        max_steps=2,
    )
    parse(train_config)  # writes tmp_path / 'train.yaml'
    monkeypatch.setattr('sys.argv', ['staticlm-research-train', str(tmp_path / 'train.yaml')])
    main()
    return Path(train_config['output_dir'])


@pytest.mark.parametrize('source', ['text', 'token blocks'])
def test_the_research_entry_point_trains_a_variant(
    train_config: dict[str, Any],
    parse: Parse,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    registry: None,
    source: str,
) -> None:
    monkeypatch.setattr(input_variants, '_subsets', lambda: RECORD)
    if source == 'token blocks':
        blocks = tmp_path / 'blocks'
        tokenize(
            TokenizeArguments(
                text_file=train_config.pop('train_file'),
                static_model_name_or_path=train_config['static_model_name_or_path'],
                output_dir=str(blocks),
                cache_dir=str(tmp_path / 'tokenize_cache'),
                block_size=8,
            )
        )
        del train_config['validation_file']
        train_config['train_blocks'] = [str(blocks)]

    saved = _train_variant(train_config, parse, tmp_path, monkeypatch)

    model = StaticLMForCausalLM.from_pretrained(saved)
    assert model.config.input_embedding == 'static_small_row_lt_0.5'
    assert _input(model).small.weight.shape == (3, 64)


def test_the_export_counts_only_the_stored_rows_of_a_subset(
    train_config: dict[str, Any], parse: Parse, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, registry: None
) -> None:
    monkeypatch.setattr(input_variants, '_subsets', lambda: RECORD)
    saved = _train_variant(train_config, parse, tmp_path, monkeypatch)
    model = StaticLMForCausalLM.from_pretrained(saved)

    counts = parameters_by_part(saved / 'model.safetensors')

    assert counts['params_input'] == sum(p.numel() for p in model.model.input_embedding.parameters())
    assert counts['params_trainable'] == model.num_parameters(only_trainable=True)
