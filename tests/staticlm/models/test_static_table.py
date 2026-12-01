from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors.numpy import save_file

from staticlm.models.static_table import load_static_table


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
