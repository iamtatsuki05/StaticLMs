import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from huggingface_hub import constants
from huggingface_hub.errors import OfflineModeIsEnabled
from huggingface_hub.file_download import HfFileMetadata
from safetensors.numpy import save_file

from staticlm.static_table import load_static_table, read_static_table, static_model_file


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


def test_random_seed_replaces_values_but_keeps_shape(tmp_path: Path) -> None:
    model = _model2vec_dir(tmp_path / 'm', np.ones((11, 5), dtype=np.float32))

    a = load_static_table(model, random_seed=12345)
    b = load_static_table(str(model), random_seed=12345)

    assert a.shape == (11, 5)
    torch.testing.assert_close(a, b)
    assert a.std() > 0.1


def test_table_source_is_gone() -> None:
    with pytest.raises(ImportError, match="cannot import name 'TableSource'"):
        from staticlm import TableSource  # type: ignore[attr-defined]  # noqa: F401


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
