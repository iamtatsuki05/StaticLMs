from itertools import islice
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from staticlm.data.window_dataset import ContiguousWindowDataset, EpochWindowDataset, RandomWindowDataset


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


def _worker_starts(path: Path, seed: int, monkeypatch: pytest.MonkeyPatch) -> list[list[int]]:
    """Window starts that dataloader workers 0 and 1 would draw, without starting worker processes.

    `get_worker_info` is what a worker process sees; replacing it runs each worker's stream in this process.
    Forking a process that has loaded torch can deadlock, as it did under pytest-xdist on macOS.
    """
    dataset = RandomWindowDataset(path, window_length=8, seed=seed)
    streams = []
    for worker_id in (0, 1):
        info = SimpleNamespace(id=worker_id, num_workers=2, seed=0, dataset=dataset)
        monkeypatch.setattr('staticlm.data.window_dataset.get_worker_info', lambda info=info: info)
        streams.append([int(s['input_ids'][0]) for s in islice(dataset, 200)])
    return streams


def test_runs_with_different_seeds_draw_different_worker_streams(
    token_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run0 = _worker_starts(token_file, seed=0, monkeypatch=monkeypatch)
    run1 = _worker_starts(token_file, seed=1, monkeypatch=monkeypatch)

    assert run0[0] != run0[1]
    assert all(a != b for a in run0 for b in run1)


def test_random_windows_need_enough_tokens(token_file: Path) -> None:
    with pytest.raises(ValueError, match='need more than'):
        RandomWindowDataset(token_file, window_length=103, seed=0)


def test_epoch_windows_read_every_window_once_per_pass(token_file: Path) -> None:
    dataset = EpochWindowDataset(token_file, window_length=10, seed=0)
    firsts = [int(sample['input_ids'][0]) for sample in islice(dataset, 30)]
    for sample in islice(dataset, 3):
        ids = sample['input_ids']
        assert ids.dtype == torch.int64 and torch.equal(ids, sample['labels'])
        assert torch.equal(ids, torch.arange(int(ids[0]), int(ids[0]) + 10))

    # 103 tokens hold 10 full windows; each of the three passes reads all of them, in its own order.
    passes = [firsts[0:10], firsts[10:20], firsts[20:30]]
    assert all(sorted(p) == list(range(0, 100, 10)) for p in passes)
    assert passes[0] != passes[1]
    assert firsts == [int(s['input_ids'][0]) for s in islice(EpochWindowDataset(token_file, 10, seed=0), 30)]
    assert firsts != [int(s['input_ids'][0]) for s in islice(EpochWindowDataset(token_file, 10, seed=1), 30)]


def test_epoch_windows_split_one_order_between_workers(token_file: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    dataset = EpochWindowDataset(token_file, window_length=10, seed=0)
    seen = []
    for worker_id in range(2):
        info = SimpleNamespace(id=worker_id, num_workers=2)
        monkeypatch.setattr('staticlm.data.window_dataset.get_worker_info', lambda info=info: info)
        seen += [int(sample['input_ids'][0]) for sample in islice(dataset, 5)]
    assert sorted(seen) == list(range(0, 100, 10))


def test_epoch_windows_need_one_full_window(token_file: Path) -> None:
    with pytest.raises(ValueError, match='need at least'):
        EpochWindowDataset(token_file, window_length=104, seed=0)


def test_epoch_windows_reject_more_workers_than_windows(token_file: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    dataset = EpochWindowDataset(token_file, window_length=60, seed=0)  # one full window
    info = SimpleNamespace(id=1, num_workers=2)
    monkeypatch.setattr('staticlm.data.window_dataset.get_worker_info', lambda: info)
    with pytest.raises(ValueError, match='dataloader workers'):
        next(iter(dataset))
