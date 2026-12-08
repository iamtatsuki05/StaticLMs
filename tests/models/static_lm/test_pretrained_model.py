"""Behaviour every staticlms model shares: a static table read from a model2vec model, which stays frozen through
saving, loading and training."""

import hashlib
import json
import shutil
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
from huggingface_hub.errors import StrictDataclassClassValidationError
from safetensors.numpy import save_file
from transformers import AutoModelForCausalLM, BertTokenizer

from staticlms import (
    StaticLMConfig,
    StaticLMForCausalLM,
    StaticLMForMaskedLM,
    StaticLMModel,
    StaticLMPreTrainedModel,
    load_static_table,
)
from tests.text_configs import SMALL_GPT2
from tests.text_data import FIRST_WORD_ID, SPECIAL_TOKENS, save_tokenizer

V, D = 11, 4

MODELS: dict[str, Callable[[], StaticLMForCausalLM]] = {
    'static_lm': lambda: StaticLMForCausalLM(
        StaticLMConfig(
            vocab_size=V,
            embedding_size=D,
            input_embedding='static',
            text_config=SMALL_GPT2 | {'n_embd': 8, 'n_positions': 16},
        ),
        torch.randn(V, D),
    ),
}


def _loaders(path: Path, model_class: type[StaticLMForCausalLM]) -> list[StaticLMForCausalLM]:
    with_info, _ = model_class.from_pretrained(path, output_loading_info=True)
    return [model_class.from_pretrained(path), AutoModelForCausalLM.from_pretrained(path), with_info]


@pytest.mark.parametrize('name', sorted(MODELS))
def test_loaded_static_table_stays_frozen(tmp_path: Path, name: str) -> None:
    model = MODELS[name]()
    model.save_pretrained(tmp_path)

    for loaded in _loaders(tmp_path, type(model)):
        # A table among the parameters would be fine-tuned along with the rest of the model.
        table = loaded.static_table
        assert table is not None and model.static_table is not None
        assert dict(loaded.named_buffers())['model.static_table'] is table
        assert torch.equal(table, model.static_table)
        assert all(p is not table for p in loaded.parameters())


@pytest.mark.parametrize('bare', [False, True])
@pytest.mark.parametrize('name', sorted(MODELS))
def test_the_token_embeddings_cannot_be_resized_or_replaced(name: str, bare: bool) -> None:
    head = MODELS[name]()
    model = head.model if bare else head
    x = torch.randint(0, V, (2, 8))
    with torch.no_grad():
        before = model(x)[0]
    kind = type(model).__name__

    with pytest.raises(NotImplementedError, match=f'^{kind} cannot resize .* the {V} rows of its static table'):
        model.resize_token_embeddings(V + 1)
    with pytest.raises(
        NotImplementedError, match=f'^{kind} cannot take another input embedding.*config.input_embedding'
    ):
        model.set_input_embeddings(torch.nn.Embedding(V, 8))

    # The accessors that transformers reads are left as they are.
    assert model.get_input_embeddings() is head.model.input_embedding
    if not bare:
        assert model.get_output_embeddings() is head.lm_head
    with torch.no_grad():
        torch.testing.assert_close(model(x)[0], before, rtol=0, atol=0)


@pytest.mark.parametrize('name', sorted(MODELS))
def test_training_a_loaded_model_leaves_the_table_unchanged(tmp_path: Path, name: str) -> None:
    MODELS[name]().save_pretrained(tmp_path)
    model = AutoModelForCausalLM.from_pretrained(tmp_path).train()
    table = model.static_table.detach().clone()
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=0.1, weight_decay=0.1)
    x = torch.randint(0, V, (2, 8))
    loss = model(x, labels=x).loss
    loss.backward()
    optimizer.step()
    assert torch.equal(model.static_table, table)


def _write_model2vec(path: Path, rows: int, width: int) -> Path:
    path.mkdir()
    save_file(
        {'embeddings': np.random.default_rng(0).standard_normal((rows, width)).astype(np.float32)},
        path / 'model.safetensors',
    )
    save_tokenizer(path, rows)
    return path


@pytest.mark.parametrize('model_class', [StaticLMModel, StaticLMForCausalLM, StaticLMForMaskedLM])
def test_from_model2vec_holds_the_table_and_records_it(
    tmp_path: Path, model_class: type[StaticLMPreTrainedModel]
) -> None:
    source = _write_model2vec(tmp_path / 'static_model', V, D)
    text_config = SMALL_GPT2 | {'n_embd': 8, 'n_positions': 16}

    model = model_class.from_model2vec(source, revision=None, input_embedding='static', text_config=text_config)

    assert type(model) is model_class
    table = model.static_table
    assert isinstance(table, torch.Tensor) and torch.equal(table, load_static_table(source))
    config = model.config
    assert (config.vocab_size, config.embedding_size) == (11, 4)
    assert (config.static_model_id, config.static_model_revision, config.static_table_random_seed) == (
        None,
        None,
        None,
    )
    assert config.static_model_sha256 == hashlib.sha256((source / 'model.safetensors').read_bytes()).hexdigest()
    assert (config.output_embedding_size, config.output_static_model_id, config.output_static_model_sha256) == (
        None,
        None,
        None,
    )


def test_from_model2vec_records_a_separate_output_table(tmp_path: Path) -> None:
    source = _write_model2vec(tmp_path / 'static_model', V, D)
    output = _write_model2vec(tmp_path / 'output_model', V, 6)

    model = StaticLMForCausalLM.from_model2vec(
        source,
        output_model_name_or_path=output,
        output_embedding='static',
        text_config=SMALL_GPT2 | {'n_embd': 8, 'n_positions': 16},
    )

    config = model.config
    assert (config.vocab_size, config.embedding_size, config.output_embedding_size) == (11, 4, 6)
    assert (config.output_static_model_id, config.output_static_model_revision) == (None, None)
    assert config.output_static_model_sha256 == hashlib.sha256((output / 'model.safetensors').read_bytes()).hexdigest()
    assert torch.equal(dict(model.named_buffers())['output_static_table'], load_static_table(output))


COMMIT = 'a' * 40


def _fake_hub(
    monkeypatch: pytest.MonkeyPatch, cache: Path, repositories: dict[str, Path]
) -> list[tuple[str, str | None]]:
    """Serve `repositories` (Hub id -> local model2vec directory) through `hf_hub_download`, which returns each file
    from the cache's `snapshots/COMMIT/` whatever the revision. Returns the calls as `(repo_id, revision)`."""
    calls: list[tuple[str, str | None]] = []

    def hub_download(
        repo_id: str, filename: str, revision: str | None = None, dry_run: bool = False, **kw: Any
    ) -> Any:
        snapshot = cache / repo_id.replace('/', '--') / 'snapshots' / COMMIT
        if dry_run:  # what the cache holds after the download
            return SimpleNamespace(commit_hash=COMMIT, local_path=str(snapshot / filename))
        calls.append((repo_id, revision))
        snapshot.mkdir(parents=True, exist_ok=True)
        shutil.copy(repositories[repo_id] / filename, snapshot / filename)
        return str(snapshot / filename)

    monkeypatch.setattr('staticlms.static_table.hf_hub_download', hub_download)
    return calls


def test_from_model2vec_records_a_hub_table_by_id_and_resolved_commit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = _write_model2vec(tmp_path / 'static_model', V, D)
    output = _write_model2vec(tmp_path / 'output_model', V, 6)
    calls = _fake_hub(monkeypatch, tmp_path / 'cache', {'org/static': source, 'org/output': output})
    tokenizers: list[tuple[str, str | None]] = []

    def hub_tokenizer(name: str, revision: str | None = None) -> BertTokenizer:
        tokenizers.append((name, revision))
        return BertTokenizer.from_pretrained(source)

    monkeypatch.setattr('staticlms.models.static_lm.modeling_static_lm.AutoTokenizer.from_pretrained', hub_tokenizer)

    model = StaticLMForCausalLM.from_model2vec(
        'org/static',
        revision='v1',
        output_model_name_or_path='org/output',
        output_embedding='static',
        random_seed=7,
        text_config=SMALL_GPT2,
    )

    assert calls == [('org/static', 'v1'), ('org/output', None)]
    # The vocabularies are compared at the commits the tables were read at.
    assert tokenizers == [('org/static', COMMIT), ('org/output', COMMIT)]
    config = model.config
    assert (config.static_model_id, config.static_model_revision, config.static_table_random_seed) == (
        'org/static',
        COMMIT,
        7,
    )
    assert (config.output_static_model_id, config.output_static_model_revision) == ('org/output', COMMIT)
    assert config.static_model_sha256 == hashlib.sha256((source / 'model.safetensors').read_bytes()).hexdigest()
    assert config.output_static_model_sha256 == hashlib.sha256((output / 'model.safetensors').read_bytes()).hexdigest()


def test_a_saved_model_keeps_no_path_of_a_local_table(tmp_path: Path) -> None:
    source = _write_model2vec(tmp_path / 'static_model', V, D)
    output = _write_model2vec(tmp_path / 'output_model', V, 6)
    model = StaticLMForCausalLM.from_model2vec(
        source, output_model_name_or_path=output, output_embedding='static', text_config=SMALL_GPT2
    )

    model.save_pretrained(tmp_path / 'saved')

    saved = {file.name: file.read_bytes() for file in (tmp_path / 'saved').iterdir()}
    assert 'config.json' in saved and all(str(tmp_path).encode() not in content for content in saved.values())


@pytest.mark.parametrize(
    ('name', 'value', 'replacement'),
    [
        ('num_layers', 4, 'text_config.num_hidden_layers'),
        ('num_heads', 8, 'text_config.num_attention_heads'),
        ('max_positions', 128, 'text_config.max_position_embeddings'),
        ('static_dim', 64, 'embedding_size'),
        ('static_model_name_or_path', '/data/potion-base-8M', 'static_model_id'),
        ('output_static_model_name_or_path', '/data/potion-base-8M', 'output_static_model_id'),
    ],
)
def test_a_saved_config_with_a_field_of_earlier_versions_is_refused_naming_its_replacement(
    tmp_path: Path, name: str, value: Any, replacement: str
) -> None:
    model = MODELS['static_lm']()
    model.save_pretrained(tmp_path)
    config = json.loads((tmp_path / 'config.json').read_text())
    (tmp_path / 'config.json').write_text(json.dumps(config | {name: value}))

    with pytest.raises(ValueError, match=f'retired fields: {name} is retired: use {replacement}'):
        StaticLMForCausalLM.from_pretrained(tmp_path)
    with pytest.raises(ValueError, match=f'{name} is retired'):
        StaticLMConfig(**{name: value})


@pytest.mark.parametrize(
    ('keywords', 'message'),
    [
        (
            {'input_embeding': 'static'},
            r"lacks: \['input_embeding'\] \(input_embeding: did you mean input_embedding\?\)",
        ),
        ({'n_layer': 4}, r"lacks: \['n_layer'\] \(n_layer describes the Transformer and belongs in text_config\)"),
        ({'device_map': 'cpu'}, r"from_model2vec has keys that StaticLMConfig lacks: \['device_map'\]"),
        ({'num_layers': 2}, r"lacks: \['num_layers'\] \(num_layers is retired: use text_config.num_hidden_layers\)"),
    ],
)
def test_from_model2vec_refuses_keywords_that_are_not_config_fields(
    tmp_path: Path, keywords: dict[str, Any], message: str
) -> None:
    source = _write_model2vec(tmp_path / 'static_model', V, D)
    with pytest.raises(ValueError, match=message):
        StaticLMForCausalLM.from_model2vec(source, **keywords)


def test_from_model2vec_builds_in_the_config_dtype(tmp_path: Path) -> None:
    source = _write_model2vec(tmp_path / 'static_model', V, D)
    model = StaticLMForCausalLM.from_model2vec(
        source,
        input_embedding='static',
        dtype='bfloat16',
        text_config=SMALL_GPT2 | {'n_embd': 8, 'n_positions': 16},
    )
    assert {t.dtype for t in model.state_dict().values()} == {torch.bfloat16}


@pytest.mark.parametrize(
    ('model_class', 'config', 'message'),
    [
        (StaticLMPreTrainedModel, None, 'StaticLMPreTrainedModel is a base class'),
        (StaticLMForCausalLM, 'config.json', 'config must be a StaticLMConfig, got str'),
    ],
)
def test_from_model2vec_refuses_a_base_class_or_another_config(
    tmp_path: Path, model_class: type[StaticLMPreTrainedModel], config: object, message: str
) -> None:
    source = _write_model2vec(tmp_path / 'static_model', V, D)
    with pytest.raises(TypeError, match=message):
        model_class.from_model2vec(source, config=config)  # type: ignore[arg-type]


def test_from_model2vec_leaves_the_given_config_unchanged(tmp_path: Path) -> None:
    source = _write_model2vec(tmp_path / 'static_model', V, D)
    config = StaticLMConfig(text_config=SMALL_GPT2 | {'n_embd': 8, 'n_positions': 16})
    before = config.to_dict()

    model = StaticLMForCausalLM.from_model2vec(source, config=config)

    assert config.to_dict() == before
    assert model.config.vocab_size == V and config.vocab_size != V


def test_from_model2vec_takes_a_config_or_its_fields_not_both(tmp_path: Path) -> None:
    source = _write_model2vec(tmp_path / 'static_model', V, D)
    with pytest.raises(TypeError, match=r"got both config and the config fields \['input_embedding'\]"):
        StaticLMForCausalLM.from_model2vec(source, config=StaticLMConfig(), input_embedding='static')


def test_from_model2vec_refuses_an_output_table_of_another_vocabulary(tmp_path: Path) -> None:
    source = _write_model2vec(tmp_path / 'static_model', V, D)
    output = _write_model2vec(tmp_path / 'output_model', V - 1, 6)
    with pytest.raises(
        ValueError, match=f'has {V - 1} rows, but .* has {V}; the two tables must share one vocabulary'
    ):
        StaticLMForCausalLM.from_model2vec(source, output_model_name_or_path=output, output_embedding='static')


def test_from_model2vec_refuses_an_output_table_whose_tokens_have_other_ids(tmp_path: Path) -> None:
    source = _write_model2vec(tmp_path / 'static_model', V, D)
    output = _write_model2vec(tmp_path / 'output_model', V, 6)
    vocab = SPECIAL_TOKENS + [f'w{i}' for i in range(V - FIRST_WORD_ID)]
    vocab[5], vocab[6] = vocab[6], vocab[5]
    BertTokenizer(vocab={token: i for i, token in enumerate(vocab)}).save_pretrained(output)
    with pytest.raises(ValueError, match=r"give 2 tokens different ids, for example \['w0', 'w1'\]"):
        StaticLMForCausalLM.from_model2vec(source, output_model_name_or_path=output, output_embedding='static')


@pytest.mark.parametrize(
    ('model_class', 'output', 'revision', 'message'),
    [
        (StaticLMForCausalLM, False, 'v1', 'output_revision needs output_model_name_or_path'),
        (StaticLMModel, True, None, 'StaticLMModel has no output layer'),
    ],
)
def test_from_model2vec_checks_the_output_table_arguments(
    tmp_path: Path, model_class: type[StaticLMPreTrainedModel], output: bool, revision: str | None, message: str
) -> None:
    source = _write_model2vec(tmp_path / 'static_model', V, D)
    output_model = _write_model2vec(tmp_path / 'output_model', V, 6) if output else None
    with pytest.raises(ValueError, match=message):
        model_class.from_model2vec(source, output_model_name_or_path=output_model, output_revision=revision)


def test_from_model2vec_cuts_a_larger_table_to_the_tokenizer_it_trains_with(tmp_path: Path) -> None:
    source = _write_model2vec(tmp_path / 'large', V + 6, D)
    tokenizer = save_tokenizer(tmp_path / 'small_tokenizer', V)
    text_config = SMALL_GPT2 | {'n_embd': 8, 'n_positions': 16}

    model = StaticLMForCausalLM.from_model2vec(
        source, tokenizer_name_or_path=tmp_path / 'small_tokenizer', input_embedding='static', text_config=text_config
    )

    assert (model.config.vocab_size, model.config.static_table_rows) == (len(tokenizer), V + 6)
    rows = torch.from_numpy(np.random.default_rng(0).standard_normal((V + 6, D)).astype(np.float32))[:V]
    # Scaled on the rows it keeps: their median length is 1, whatever the cut rows held.
    assert model.static_table is not None
    torch.testing.assert_close(model.static_table, rows / rows.norm(dim=1).median())
    assert model(torch.tensor([[V - 1]])).logits.shape == (1, 1, V)


def test_from_model2vec_keeps_every_row_when_the_tokenizer_matches_the_table(tmp_path: Path) -> None:
    source = _write_model2vec(tmp_path / 'static_model', V, D)
    save_tokenizer(tmp_path / 'tokenizer', V)

    model = StaticLMForCausalLM.from_model2vec(
        source, tokenizer_name_or_path=tmp_path / 'tokenizer', input_embedding='static', text_config=SMALL_GPT2
    )

    assert (model.config.vocab_size, model.config.static_table_rows) == (V, None)
    table = model.static_table
    assert table is not None and torch.equal(table, load_static_table(source))


def test_from_model2vec_refuses_a_tokenizer_with_more_tokens_than_the_table_has_rows(tmp_path: Path) -> None:
    source = _write_model2vec(tmp_path / 'static_model', V, D)
    save_tokenizer(tmp_path / 'tokenizer', V + 1)
    with pytest.raises(ValueError, match=f'has {V} rows, fewer than the {V + 1} tokens of the tokenizer of'):
        StaticLMForCausalLM.from_model2vec(source, tokenizer_name_or_path=tmp_path / 'tokenizer')


def test_from_model2vec_refuses_a_tokenizer_that_is_not_the_first_part_of_the_tables(tmp_path: Path) -> None:
    source = _write_model2vec(tmp_path / 'large', V + 6, D)
    vocab = SPECIAL_TOKENS + [f'w{i}' for i in range(V - FIRST_WORD_ID)]
    vocab[7] = 'other'
    BertTokenizer(vocab={token: i for i, token in enumerate(vocab)}).save_pretrained(tmp_path / 'tokenizer')
    with pytest.raises(ValueError, match=r"id 7 is 'other' there and 'w2' here \(1 ids differ\)"):
        StaticLMForCausalLM.from_model2vec(source, tokenizer_name_or_path=tmp_path / 'tokenizer')


def test_from_model2vec_takes_a_tokenizer_revision_only_with_a_tokenizer(tmp_path: Path) -> None:
    source = _write_model2vec(tmp_path / 'static_model', V, D)
    with pytest.raises(ValueError, match='tokenizer_revision needs tokenizer_name_or_path'):
        StaticLMForCausalLM.from_model2vec(source, tokenizer_revision='main')


def test_a_config_records_a_cut_only_above_its_vocabulary() -> None:
    with pytest.raises(StrictDataclassClassValidationError, match='static_table_rows records a table cut'):
        StaticLMConfig(vocab_size=V, static_table_rows=V).validate()


def test_from_model2vec_cuts_a_quantised_and_weighted_table_after_applying_them(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    tensors = {
        'embeddings': rng.standard_normal((5, D)).astype(np.float32),
        'mapping': rng.integers(0, 5, V + 6),
        'weights': rng.uniform(0.5, 2.0, V + 6).astype(np.float32),
    }
    (tmp_path / 'large').mkdir()
    save_file(tensors, tmp_path / 'large' / 'model.safetensors')
    save_tokenizer(tmp_path / 'large', V + 6)
    save_tokenizer(tmp_path / 'small_tokenizer', V)

    model = StaticLMForCausalLM.from_model2vec(
        tmp_path / 'large', tokenizer_name_or_path=tmp_path / 'small_tokenizer', input_embedding='static'
    )

    assert (model.config.vocab_size, model.config.static_table_rows) == (V, V + 6)
    rows = torch.from_numpy(tensors['embeddings'][tensors['mapping']] * tensors['weights'][:, None])[:V]
    assert model.static_table is not None
    torch.testing.assert_close(model.static_table, rows / rows.norm(dim=1).median())


def test_from_model2vec_refuses_an_output_table_beside_a_cut_and_a_revision_of_a_local_tokenizer(
    tmp_path: Path,
) -> None:
    source = _write_model2vec(tmp_path / 'large', V + 6, D)
    output = _write_model2vec(tmp_path / 'output_model', V, 6)
    save_tokenizer(tmp_path / 'tokenizer', V)
    with pytest.raises(ValueError, match='a separate output table is not read beside a table cut'):
        StaticLMForCausalLM.from_model2vec(
            source,
            tokenizer_name_or_path=tmp_path / 'tokenizer',
            output_model_name_or_path=output,
            output_embedding='static',
        )
    with pytest.raises(ValueError, match="is a local directory, so revision='main' cannot apply to it"):
        StaticLMForCausalLM.from_model2vec(
            source, tokenizer_name_or_path=tmp_path / 'tokenizer', tokenizer_revision='main'
        )


def test_from_model2vec_cuts_the_random_table_control_to_the_tokenizer(tmp_path: Path) -> None:
    source = _write_model2vec(tmp_path / 'large', V + 6, D)
    save_tokenizer(tmp_path / 'tokenizer', V)
    model = StaticLMForCausalLM.from_model2vec(
        source, tokenizer_name_or_path=tmp_path / 'tokenizer', random_seed=3, input_embedding='static'
    )
    config = model.config
    assert (config.vocab_size, config.static_table_rows, config.static_table_random_seed) == (V, V + 6, 3)
    noise = torch.randn((V, D), generator=torch.Generator().manual_seed(3))
    assert model.static_table is not None
    torch.testing.assert_close(model.static_table, noise / noise.norm(dim=1).median())
