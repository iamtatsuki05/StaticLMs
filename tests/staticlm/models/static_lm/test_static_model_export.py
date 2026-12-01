import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from model2vec import StaticModel
from transformers import BertTokenizer

from staticlm import (
    InputEmbedding,
    StaticLMConfig,
    StaticLMForCausalLM,
    StaticLMForMaskedLM,
    StaticLMPreTrainedModel,
)
from staticlm.models.input_embeddings import ProjectedInput
from staticlm.models.static_lm import modeling_static_lm
from tests.staticlm.models.static_lm.test_modeling_static_lm import BERT, D, H, V, gpt2

WORDS = ['the', 'cat', 'sat', 'on', 'a', 'mat', 'dog', 'ran', 'to', 'red', 'big', 'small', 'old', 'new', 'sun', 'sky']
TOKENS = ['[PAD]', '[UNK]', '[CLS]', '[SEP]', '[MASK]', *WORDS, '##s', '##ed']
REFUSED = [InputEmbedding.STATIC, InputEmbedding.STATIC_UNIT]
BODIES = [(StaticLMForCausalLM, gpt2()), (StaticLMForMaskedLM, BERT)]


def tokenizer() -> BertTokenizer:
    assert len(TOKENS) == V
    return BertTokenizer(vocab={token: i for i, token in enumerate(TOKENS)})


def make_model(input_embedding: str, model_class: type[StaticLMPreTrainedModel], text_config: dict[str, Any]) -> Any:
    torch.manual_seed(0)
    config = StaticLMConfig(vocab_size=V, embedding_size=D, input_embedding=input_embedding, text_config=text_config)
    model = model_class(config, torch.randn(V, D)).eval()
    embedding = model.model.input_embedding
    if isinstance(embedding, ProjectedInput) and embedding.rows_table is not None:
        with torch.no_grad():  # stands in for training, so that the copy no longer equals the frozen table
            embedding.rows_table.add_(torch.randn(V, D))
    return model


@pytest.mark.parametrize(('model_class', 'text_config'), BODIES)
@pytest.mark.parametrize('input_embedding', [name for name in InputEmbedding if name not in REFUSED])
def test_exports_one_row_per_token_equal_to_the_models_own_token_input(
    input_embedding: str,
    model_class: type[StaticLMPreTrainedModel],
    text_config: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = make_model(input_embedding, model_class, text_config)
    embedding = model.model.input_embedding
    monkeypatch.setattr(modeling_static_lm, 'EXPORT_ROWS', 5)  # several calls for the 23 tokens

    exported = model.to_static_model(tokenizer())

    assert exported.tokens == tuple(TOKENS)
    if input_embedding == 'static_init':
        assert exported.embedding.shape == (V, D)
        np.testing.assert_array_equal(exported.embedding, embedding.rows_table.detach().numpy())
        assert not np.array_equal(exported.embedding, model.static_table.numpy())
    elif input_embedding == 'learned':
        assert exported.embedding.shape == (V, H)
        np.testing.assert_array_equal(exported.embedding, embedding.embedding.weight.detach().numpy())
    else:
        with torch.no_grad():  # every token alone, as a sequence of length 1
            single = embedding(torch.arange(V)[:, None], model.static_table)[:, 0]
        assert exported.embedding.shape == (V, H)
        np.testing.assert_allclose(exported.embedding, single.numpy(), rtol=0, atol=1e-6)


@pytest.mark.parametrize('input_embedding', REFUSED)
def test_refuses_a_model_whose_token_input_is_the_fixed_table(input_embedding: str) -> None:
    model = make_model(input_embedding, StaticLMForCausalLM, gpt2())
    with pytest.raises(ValueError, match='fixed static table'):
        model.to_static_model(tokenizer())


def test_refuses_a_tokenizer_with_another_vocabulary_size() -> None:
    model = make_model('learned', StaticLMForCausalLM, gpt2())
    short = BertTokenizer(vocab={token: i for i, token in enumerate(TOKENS[:-1])})
    with pytest.raises(ValueError, match='does not match number of vectors'):
        model.to_static_model(short)


def test_names_the_extra_when_model2vec_is_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    model = make_model('learned', StaticLMForCausalLM, gpt2())
    monkeypatch.setitem(sys.modules, 'model2vec', None)
    with pytest.raises(ImportError, match=r'staticlm\[model2vec\]'):
        model.to_static_model(tokenizer())


@pytest.mark.parametrize('normalize', [False, True])
def test_saved_model_loads_with_the_same_vectors_and_tokens(tmp_path: Path, normalize: bool) -> None:
    exported = make_model('static_small', StaticLMForMaskedLM, BERT).to_static_model(tokenizer(), normalize=normalize)
    exported.save_pretrained(tmp_path)

    loaded = StaticModel.from_pretrained(tmp_path)

    sentences = ['the cat sat on a mat', 'a big dog ran to the red sun']
    np.testing.assert_array_equal(loaded.embedding, exported.embedding)
    assert loaded.tokens == exported.tokens
    assert loaded.tokenize(sentences) == exported.tokenize(sentences)
    assert loaded.normalize is normalize
    np.testing.assert_array_equal(loaded.encode(sentences), exported.encode(sentences))


def test_encodes_a_sentence_as_the_mean_of_its_token_rows() -> None:
    model = make_model('static_init', StaticLMForCausalLM, gpt2())
    sentence = 'the big cat sat on the mat'
    ids = tokenizer()(sentence, add_special_tokens=False).input_ids
    rows = model.model.input_embedding.rows_table.detach().numpy()[ids]

    plain = model.to_static_model(tokenizer())
    unit = model.to_static_model(tokenizer(), normalize=True)

    mean = rows.mean(0)
    np.testing.assert_allclose(plain.encode(sentence), mean, rtol=0, atol=1e-6)
    np.testing.assert_allclose(unit.encode(sentence), mean / np.linalg.norm(mean), rtol=0, atol=1e-6)


def test_sentence_transformers_loads_the_saved_model(tmp_path: Path) -> None:
    pytest.importorskip('sentence_transformers')
    from sentence_transformers import SentenceTransformer

    exported = make_model('learned', StaticLMForMaskedLM, BERT).to_static_model(tokenizer(), normalize=True)
    exported.save_pretrained(tmp_path)
    sentences = ['the cat sat on a mat', 'a big dog ran to the red sun']

    encoder = SentenceTransformer(str(tmp_path), device='cpu')

    assert encoder.get_embedding_dimension() == H
    np.testing.assert_allclose(encoder.encode(sentences), exported.encode(sentences), rtol=0, atol=1e-6)
