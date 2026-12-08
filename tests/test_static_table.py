import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from huggingface_hub import constants
from huggingface_hub.errors import OfflineModeIsEnabled
from huggingface_hub.file_download import HfFileMetadata
from model2vec import StaticModel
from safetensors.numpy import save_file

from staticlms.static_table import load_static_table, read_static_table, static_model_file
from tests.text_data import FIRST_WORD_ID, save_tokenizer


def _model2vec_dir(path: Path, rows: np.ndarray) -> Path:
    path.mkdir()
    save_file({'embeddings': rows}, path / 'model.safetensors')
    return path


def test_table_is_scaled_to_unit_median_norm(tmp_path: Path) -> None:
    raw = np.random.default_rng(0).standard_normal((11, 5)).astype(np.float32) * 3

    table = load_static_table(_model2vec_dir(tmp_path / 'm', raw))

    assert table.dtype == torch.float32
    torch.testing.assert_close(table.norm(dim=1).median(), torch.tensor(1.0))
    torch.testing.assert_close(table * float(np.median(np.linalg.norm(raw, axis=1))), torch.from_numpy(raw))


def test_table_without_weights_or_mapping_is_the_embeddings_scaled(tmp_path: Path) -> None:
    raw = np.random.default_rng(0).standard_normal((11, 5)).astype(np.float16)

    table = load_static_table(_model2vec_dir(tmp_path / 'm', raw))

    rows = torch.from_numpy(raw.astype(np.float32))
    torch.testing.assert_close(table, rows / rows.norm(dim=1).median(), rtol=0, atol=0)


V, D, CLUSTERS = 40, 8, 10


@pytest.mark.parametrize('keys', [('weights',), ('mapping',), ('weights', 'mapping')])
def test_each_row_is_the_vector_model2vec_gives_the_token(tmp_path: Path, keys: tuple[str, ...]) -> None:
    rng = np.random.default_rng(0)
    tensors: dict[str, np.ndarray] = {
        'embeddings': rng.standard_normal((CLUSTERS if 'mapping' in keys else V, D)).astype(np.float32)
    }
    if 'weights' in keys:
        tensors['weights'] = rng.uniform(0.1, 3.0, V).astype(np.float32)
    if 'mapping' in keys:
        tensors['mapping'] = rng.integers(0, CLUSTERS, V)
    save_file(tensors, tmp_path / 'model.safetensors')
    save_tokenizer(tmp_path, V)
    (tmp_path / 'config.json').write_text('{"model_type": "model2vec", "normalize": false}')
    words = [f'w{i}' for i in range(V - FIRST_WORD_ID)]

    table = load_static_table(tmp_path)

    # model2vec embeds a text of one word as that token's vector; [UNK] it leaves out, so only the words are compared.
    by_model2vec = torch.from_numpy(StaticModel.from_pretrained(tmp_path).encode(words))
    assert table.shape == (V, D)
    torch.testing.assert_close(table.norm(dim=1).median(), torch.tensor(1.0))
    scale = by_model2vec[0].norm() / table[FIRST_WORD_ID].norm()
    torch.testing.assert_close(table[FIRST_WORD_ID:] * scale, by_model2vec, rtol=1e-6, atol=0)


@pytest.mark.parametrize(
    ('tensors', 'message'),
    [
        ({'embeddings': np.ones((4, 2), np.float32), 'scales': np.ones(4, np.float32)}, r"\['scales'\]"),
        ({'embeddings': np.ones((4, 2), np.float32), 'mapping': np.array([0, 1, 4])}, 'mapping in'),
        ({'embeddings': np.ones((4, 2), np.float32), 'mapping': np.zeros(4, np.float32)}, 'mapping in'),
        ({'embeddings': np.ones((4, 2), np.float32), 'weights': np.ones(3, np.float32)}, 'weights in'),
        (
            {'embeddings': np.ones((2, 2), np.float32), 'weights': np.ones(2), 'mapping': np.zeros(3, int)},
            'weights in',
        ),
    ],
)
def test_tensors_that_do_not_give_each_token_one_row_are_refused(
    tmp_path: Path, tensors: dict[str, np.ndarray], message: str
) -> None:
    save_file(tensors, tmp_path / 'model.safetensors')
    with pytest.raises(ValueError, match=message):
        load_static_table(tmp_path)


def test_random_seed_replaces_values_but_keeps_shape(tmp_path: Path) -> None:
    model = _model2vec_dir(tmp_path / 'm', np.ones((11, 5), dtype=np.float32))

    a = load_static_table(model, random_seed=12345)
    b = load_static_table(str(model), random_seed=12345)

    assert a.shape == (11, 5)
    torch.testing.assert_close(a, b)
    assert a.std() > 0.1


def test_table_source_is_gone() -> None:
    with pytest.raises(ImportError, match="cannot import name 'TableSource'"):
        from staticlms import TableSource  # type: ignore[attr-defined]  # noqa: F401


COMMIT = 'e' * 40


@pytest.mark.parametrize('revision', [None, 'v1'])
def test_a_hub_table_read_once_online_reads_again_offline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, revision: str | None
) -> None:
    # A cluster fills the Hub cache on a node with network and trains on nodes without it, so reading a table must
    # leave the cache able to resolve the same revision offline.
    model = _model2vec_dir(tmp_path / 'm', np.random.default_rng(0).standard_normal((11, 5)).astype(np.float32))
    content = (model / 'model.safetensors').read_bytes()
    metadata = HfFileMetadata(
        commit_hash=COMMIT,
        etag=hashlib.sha256(content).hexdigest(),
        location='https://hub.invalid/org/static/model.safetensors',
        size=len(content),
        xet_file_data=None,
    )
    # Only the network is replaced; huggingface_hub writes the cache itself.
    monkeypatch.setattr(constants, 'HF_HUB_CACHE', str(tmp_path / 'cache'))
    monkeypatch.setattr('huggingface_hub.file_download.get_hf_file_metadata', lambda *args, **kwargs: metadata)
    monkeypatch.setattr(
        'huggingface_hub.file_download._download_to_tmp_and_move',
        lambda **kwargs: kwargs['destination_path'].write_bytes(content),
    )
    online = static_model_file('org/static', revision)

    # What huggingface_hub's HTTP layer raises for every request under HF_HUB_OFFLINE=1.
    def offline_metadata(*args: Any, **kwargs: Any) -> None:
        raise OfflineModeIsEnabled('offline')

    monkeypatch.setattr(constants, 'HF_HUB_OFFLINE', True)
    monkeypatch.setattr('huggingface_hub.file_download.get_hf_file_metadata', offline_metadata)
    offline = static_model_file('org/static', revision)

    assert (online.model_id, online.revision) == (offline.model_id, offline.revision) == ('org/static', COMMIT)
    torch.testing.assert_close(read_static_table(offline.path), load_static_table(model))
