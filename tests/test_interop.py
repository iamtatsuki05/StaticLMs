"""sentence-transformers and model2vec read what staticlms saves.

sentence-transformers loads a masked language model's body through transformers' `AutoModel`, which knows
`model_type: static_lm` only after `import staticlms`. Without it, loading fails with transformers' `ValueError`
("model type `static_lm` but Transformers does not recognize this architecture"); there is no `trust_remote_code`
route, since staticlms saves no `auto_map`.
"""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from model2vec import StaticModel
from sentence_transformers import SentenceTransformer
from sentence_transformers.sentence_transformer.modules import Pooling, StaticEmbedding, Transformer

from tests.models.static_lm.test_masked_lm import H, make_model
from tests.models.static_lm.test_static_model_export import tokenizer

SENTENCES = ['the cat sat on a mat', 'a big dog ran to the red sun', 'sky']


def test_a_saved_masked_model_is_a_sentence_transformers_encoder_that_saves_and_loads(tmp_path: Path) -> None:
    model = make_model('bert', 'static_small')
    model.save_pretrained(tmp_path / 'mlm')
    tokenizer().save_pretrained(tmp_path / 'mlm')

    body = Transformer(str(tmp_path / 'mlm'))
    encoder = SentenceTransformer(modules=[body, Pooling(body.get_embedding_dimension(), 'mean')], device='cpu')
    embeddings = encoder.encode(SENTENCES)
    encoder.save_pretrained(str(tmp_path / 'encoder'))
    reloaded = SentenceTransformer(str(tmp_path / 'encoder'), device='cpu').encode(SENTENCES)

    assert embeddings.shape == (len(SENTENCES), H) and embeddings.dtype == np.float32
    batch = tokenizer()(SENTENCES, padding=True, return_tensors='pt')
    mask = batch['attention_mask'][..., None]
    with torch.no_grad():
        states = model.model(batch['input_ids'], attention_mask=batch['attention_mask']).last_hidden_state
    # The encoder is the model's body: the mean of its hidden states over each sentence's tokens.
    np.testing.assert_allclose(embeddings, ((states * mask).sum(1) / mask.sum(1)).numpy(), rtol=0, atol=1e-6)
    np.testing.assert_array_equal(reloaded, embeddings)


def test_sentence_transformers_knows_the_architecture_after_import_staticlms(tmp_path: Path) -> None:
    make_model('bert', 'static_small').save_pretrained(tmp_path)
    tokenizer().save_pretrained(tmp_path)
    # A new process, as this one has imported staticlms already.
    code = (
        'from sentence_transformers import SentenceTransformer\n'
        'try:\n'
        f"    SentenceTransformer({str(tmp_path)!r}, device='cpu')\n"
        'except ValueError as error:\n'
        "    print('refused' if 'static_lm' in str(error) else error)\n"
        'import staticlms\n'
        f"print(*SentenceTransformer({str(tmp_path)!r}, device='cpu').encode({SENTENCES!r}).shape)\n"
    )
    env = os.environ | {'HF_HUB_OFFLINE': '1'}
    out = subprocess.run([sys.executable, '-c', code], check=True, capture_output=True, text=True, env=env).stdout

    assert out.split() == ['refused', str(len(SENTENCES)), str(H)]


def test_sentence_transformers_and_model2vec_encode_an_exported_model_alike(tmp_path: Path) -> None:
    # StaticEmbedding.from_model2vec does not read model2vec's normalize; SentenceTransformer(path) adds a Normalize
    # module for it.
    exported = make_model('bert', 'static_small').to_static_model(tokenizer(), normalize=False)
    exported.save_pretrained(tmp_path)

    by_model2vec = StaticModel.from_pretrained(tmp_path).encode(SENTENCES)
    static_embedding = StaticEmbedding.from_model2vec(str(tmp_path))
    by_sentence_transformers = SentenceTransformer(modules=[static_embedding], device='cpu').encode(SENTENCES)

    assert by_model2vec.shape == (len(SENTENCES), H)
    np.testing.assert_allclose(by_model2vec, exported.encode(SENTENCES), rtol=0, atol=0)
    # Both take the mean of the same float32 rows, model2vec in numpy and sentence-transformers in torch's
    # EmbeddingBag; the order of the additions may differ, so the last bits may.
    np.testing.assert_allclose(by_sentence_transformers, by_model2vec, rtol=0, atol=1e-6)
