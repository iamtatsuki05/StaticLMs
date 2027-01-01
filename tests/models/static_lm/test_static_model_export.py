import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from model2vec import StaticModel
from transformers import BertTokenizer

from staticlms import (
    StaticLMConfig,
    StaticLMForCausalLM,
    StaticLMForMaskedLM,
    StaticLMPreTrainedModel,
)
from staticlms.models.static_lm import modeling_static_lm
from staticlms.models.static_lm.modeling_static_lm import INPUT_EMBEDDINGS
from tests.models.static_lm.test_modeling_static_lm import BERT, OUTPUTS, D, H, V, gpt2, make_output_model

WORDS = ['the', 'cat', 'sat', 'on', 'a', 'mat', 'dog', 'ran', 'to', 'red', 'big', 'small', 'old', 'new', 'sun', 'sky']
TOKENS = ['[PAD]', '[UNK]', '[CLS]', '[SEP]', '[MASK]', *WORDS, '##s', '##ed']
BODIES = [(StaticLMForCausalLM, gpt2()), (StaticLMForMaskedLM, BERT)]


def tokenizer() -> BertTokenizer:
    assert len(TOKENS) == V
    return BertTokenizer(vocab={token: i for i, token in enumerate(TOKENS)})


def by_hand(model: Any, input_embedding: str) -> np.ndarray:
    """The row of every token computed from the weights alone: the documented formula of each input embedding."""
    embedding = model.model.input_embedding
    if input_embedding == 'learned':
        return embedding.embedding.weight.detach().numpy()
    if input_embedding == 'static_direct':
        return model.static_table.detach().numpy()
    parts = {
        'learned_proj': lambda: [embedding.embedding.weight.detach()],
        'static': lambda: [model.static_table.detach()],
        'static_unit': lambda: [F.normalize(model.static_table.detach(), dim=1)],
        'static_small': lambda: [model.static_table.detach(), embedding.small.weight.detach()],
        'small_only': lambda: [embedding.small.weight.detach()],
        'static_init': lambda: [embedding.rows_table.detach()],
    }[input_embedding]()
    weight, bias = embedding.proj.weight.detach(), embedding.proj.bias.detach()
    return (torch.cat(parts, dim=1) @ weight.T + bias).numpy()


def make_model(input_embedding: str, model_class: type[StaticLMPreTrainedModel], text_config: dict[str, Any]) -> Any:
    torch.manual_seed(0)
    config = StaticLMConfig(
        vocab_size=V,
        embedding_size=H if input_embedding == 'static_direct' else D,
        input_embedding=input_embedding,
        text_config=text_config,
    )
    return model_class(config, torch.randn(V, config.embedding_size)).eval()


@pytest.mark.parametrize(('model_class', 'text_config'), BODIES)
@pytest.mark.parametrize('input_embedding', sorted(INPUT_EMBEDDINGS))
def test_exports_for_each_token_the_input_embedding_of_that_token_alone(
    input_embedding: str,
    model_class: type[StaticLMPreTrainedModel],
    text_config: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = make_model(input_embedding, model_class, text_config)
    embedding = model.model.input_embedding
    monkeypatch.setattr(modeling_static_lm, 'EXPORT_ROWS', 5)  # several calls for the 23 tokens

    exported = model.to_static_model(tokenizer())

    with torch.no_grad():  # every token alone, as a sequence of length 1
        single = embedding(torch.arange(V)[:, None], model.model.input_table)[:, 0]
    assert exported.tokens == tuple(TOKENS)
    assert exported.embedding.shape == (V, H)
    np.testing.assert_allclose(exported.embedding, single.numpy(), rtol=0, atol=1e-6)
    np.testing.assert_allclose(exported.embedding, by_hand(model, input_embedding), rtol=0, atol=1e-5)
    if input_embedding == 'learned':
        np.testing.assert_array_equal(exported.embedding, embedding.embedding.weight.detach().numpy())


@pytest.mark.parametrize('output_embedding', sorted(OUTPUTS))
def test_exports_the_input_side_whatever_the_output_layer(output_embedding: str) -> None:
    model = make_output_model(output_embedding)
    learned = make_output_model('learned')
    learned.model.load_state_dict(model.model.state_dict())

    exported = model.to_static_model(tokenizer())

    np.testing.assert_array_equal(exported.embedding, learned.to_static_model(tokenizer()).embedding)


def test_refuses_a_tokenizer_with_another_vocabulary_size() -> None:
    model = make_model('learned', StaticLMForCausalLM, gpt2())
    short = BertTokenizer(vocab={token: i for i, token in enumerate(TOKENS[:-1])})
    with pytest.raises(ValueError, match='the tokenizer has 22 tokens, but the model has vocab_size=23'):
        model.to_static_model(short)


def test_refuses_a_tokenizer_that_is_not_a_transformers_fast_tokenizer() -> None:
    model = make_model('learned', StaticLMForCausalLM, gpt2())
    with pytest.raises(TypeError, match='needs a transformers fast tokenizer.*got Tokenizer'):
        model.to_static_model(tokenizer().backend_tokenizer)


def test_names_the_extra_when_model2vec_is_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    model = make_model('learned', StaticLMForCausalLM, gpt2())
    monkeypatch.setitem(sys.modules, 'model2vec', None)
    with pytest.raises(ImportError, match=r'staticlms\[model2vec\]'):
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
    model = make_model('learned', StaticLMForCausalLM, gpt2())
    sentence = 'the big cat sat on the mat'
    ids = tokenizer()(sentence, add_special_tokens=False).input_ids
    rows = model.model.input_embedding.embedding.weight.detach().numpy()[ids]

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
