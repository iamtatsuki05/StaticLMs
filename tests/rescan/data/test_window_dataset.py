from itertools import islice
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from rescan.data.window_dataset import ContiguousWindowDataset, RandomWindowDataset


@pytest.fixture
def token_file(tmp_path: Path) -> Path:
    path = tmp_path / 'tokens.bin'
    np.arange(103, dtype=np.uint16).tofile(path)
    return path


def test_contiguous_windows_tile_the_start_of_the_file(token_file: Path) -> None:
    dataset = ContiguousWindowDataset(token_file, window_length=10)

    assert len(dataset) == 10
    assert torch.equal(dataset[0]['input_ids'], torch.arange(10))
    assert torch.equal(dataset[9]['input_ids'], torch.arange(90, 100))
    assert dataset[3]['input_ids'].dtype == torch.long
    assert torch.equal(dataset[3]['labels'], dataset[3]['input_ids'])


def test_contiguous_windows_respect_max_windows(token_file: Path) -> None:
    assert len(ContiguousWindowDataset(token_file, window_length=10, max_windows=4)) == 4
    assert len(ContiguousWindowDataset(token_file, window_length=10, max_windows=400)) == 10


def test_random_windows_are_contiguous_slices_and_seeded(token_file: Path) -> None:
    samples = list(islice(RandomWindowDataset(token_file, window_length=8, seed=3), 500))
    again = list(islice(RandomWindowDataset(token_file, window_length=8, seed=3), 500))
    other = list(islice(RandomWindowDataset(token_file, window_length=8, seed=4), 500))

    starts = [int(s['input_ids'][0]) for s in samples]
    for sample in samples:
        ids = sample['input_ids']
        assert torch.equal(ids, torch.arange(int(ids[0]), int(ids[0]) + 8))
        assert torch.equal(sample['labels'], ids)
    assert min(starts) >= 0 and max(starts) <= 103 - 8 - 1
    assert len(set(starts)) > 50
    assert starts == [int(s['input_ids'][0]) for s in again]
    assert starts != [int(s['input_ids'][0]) for s in other]


def _worker_starts(path: Path, seed: int) -> list[list[int]]:
    """Window starts of each of two dataloader workers, which take turns yielding samples."""
    dataset = RandomWindowDataset(path, window_length=8, seed=seed)
    # fork: spawned workers re-import torch, which takes about 30 s on macOS.
    loader = DataLoader(dataset, batch_size=None, num_workers=2, multiprocessing_context='fork')
    starts = [int(s['input_ids'][0]) for s in islice(loader, 400)]
    return [starts[0::2], starts[1::2]]


def test_runs_with_different_seeds_draw_different_worker_streams(token_file: Path) -> None:
    run0, run1 = _worker_starts(token_file, seed=0), _worker_starts(token_file, seed=1)

    assert run0[0] != run0[1]
    assert all(a != b for a in run0 for b in run1)


def test_random_windows_need_enough_tokens(token_file: Path) -> None:
    with pytest.raises(ValueError, match='need more than'):
        RandomWindowDataset(token_file, window_length=103, seed=0)
