"""Behaviour every staticlm model shares: a static table read from a model2vec model, which stays frozen through
saving, loading and training."""

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from safetensors.numpy import save_file
from transformers import AutoModelForCausalLM, BertTokenizer

from staticlm import (
    StaticLMConfig,
    StaticLMForCausalLM,
    StaticLMForMaskedLM,
    StaticLMModel,
    StaticLMPreTrainedModel,
    load_static_table,
)
from staticlm.models.static_lm.configuration_static_lm import DEFAULT_TEXT_CONFIG
from tests.text_data import FIRST_WORD_ID, SPECIAL_TOKENS, save_tokenizer

V, D = 11, 4

MODELS: dict[str, Callable[[], StaticLMForCausalLM]] = {
    'static_lm': lambda: StaticLMForCausalLM(
        StaticLMConfig(
            vocab_size=V,
            embedding_size=D,
            input_embedding='static',
            text_config=DEFAULT_TEXT_CONFIG | {'n_embd': 8, 'n_positions': 16},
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

    with pytest.raises(NotImplementedError) as error:
        model.resize_token_embeddings(V + 1)
    assert str(error.value) == (
        f'{kind} cannot resize its token embeddings: its vocabulary is the {V} rows of its static table. For another '
        'vocabulary, build a model from a static table of that vocabulary and train it.'
    )
    with pytest.raises(NotImplementedError) as error:
        model.set_input_embeddings(torch.nn.Embedding(V, 8))
    assert str(error.value) == (
        f'{kind} cannot take another input embedding: its forward passes the static table to the input embedding, '
        'and the rows of that table fix the vocabulary. Choose the input with config.input_embedding and build a new '
        'model.'
    )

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
    text_config = DEFAULT_TEXT_CONFIG | {'n_embd': 8, 'n_positions': 16}

    model = model_class.from_model2vec(source, revision=None, input_embedding='static', text_config=text_config)

    assert type(model) is model_class
    table = model.static_table
    assert isinstance(table, torch.Tensor) and torch.equal(table, load_static_table(source))
    config = model.config
    assert (config.vocab_size, config.embedding_size) == (11, 4)
    assert (config.static_model_name_or_path, config.static_model_revision) == (str(tmp_path / 'static_model'), None)
    assert (config.output_embedding_size, config.output_static_model_name_or_path) == (None, None)


def test_from_model2vec_records_a_separate_output_table(tmp_path: Path) -> None:
    source = _write_model2vec(tmp_path / 'static_model', V, D)
    output = _write_model2vec(tmp_path / 'output_model', V, 6)

    model = StaticLMForCausalLM.from_model2vec(
        source,
        output_model_name_or_path=output,
        output_embedding='static',
        text_config=DEFAULT_TEXT_CONFIG | {'n_embd': 8, 'n_positions': 16},
    )

    config = model.config
    assert (config.vocab_size, config.embedding_size, config.output_embedding_size) == (11, 4, 6)
    assert (config.output_static_model_name_or_path, config.output_static_model_revision) == (
        str(tmp_path / 'output_model'),
        None,
    )
    assert torch.equal(dict(model.named_buffers())['output_static_table'], load_static_table(output))


@pytest.mark.parametrize(
    ('keywords', 'message'),
    [
        (
            {'input_embeding': 'static'},
            r"lacks: \['input_embeding'\] \(input_embeding: did you mean input_embedding\?\)",
        ),
        ({'n_layer': 4}, r"lacks: \['n_layer'\] \(n_layer describes the Transformer and belongs in text_config\)"),
        ({'device_map': 'cpu'}, r"from_model2vec has keys that StaticLMConfig lacks: \['device_map'\]"),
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
        text_config=DEFAULT_TEXT_CONFIG | {'n_embd': 8, 'n_positions': 16},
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
    config = StaticLMConfig(text_config=DEFAULT_TEXT_CONFIG | {'n_embd': 8, 'n_positions': 16})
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
