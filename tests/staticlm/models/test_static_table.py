from pathlib import Path

import numpy as np
import torch

from staticlm.models.static_table import load_static_table


def test_npy_table_is_scaled_to_unit_median_norm(tmp_path: Path) -> None:
    raw = np.random.default_rng(0).standard_normal((11, 5)).astype(np.float32) * 3
    np.save(tmp_path / 't.npy', raw)

    table = load_static_table('npy', tmp_path / 't.npy')

    assert table.dtype == torch.float32
    torch.testing.assert_close(table.norm(dim=1).median(), torch.tensor(1.0))
    torch.testing.assert_close(table * float(np.median(np.linalg.norm(raw, axis=1))), torch.from_numpy(raw))


def test_random_seed_replaces_values_but_keeps_shape(tmp_path: Path) -> None:
    np.save(tmp_path / 't.npy', np.ones((11, 5), dtype=np.float32))

    a = load_static_table('npy', tmp_path / 't.npy', random_seed=12345)
    b = load_static_table('npy', tmp_path / 't.npy', random_seed=12345)

    assert a.shape == (11, 5)
    torch.testing.assert_close(a, b)
    assert a.std() > 0.1
