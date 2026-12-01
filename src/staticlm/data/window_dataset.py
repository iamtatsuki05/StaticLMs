"""Fixed-length windows over a flat uint16 token file.

Every sample is `{"input_ids": (T,) long, "labels": (T,) long}` with the same ids in both.
"""

from collections.abc import Iterator
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, IterableDataset, get_worker_info

Sample = dict[str, torch.Tensor]


def load_tokens(path: str | Path) -> np.ndarray:
    """Read a `.bin` file written by `staticlm.data.prepare` into memory."""
    return np.fromfile(path, dtype=np.uint16)


def _sample(window: np.ndarray) -> Sample:
    ids = torch.from_numpy(window.astype(np.int64))
    return {'input_ids': ids, 'labels': ids}


class RandomWindowDataset(IterableDataset[Sample]):
    """Endless windows starting at uniformly random offsets, drawn with replacement.

    Args:
        path: Token file.
        window_length: Tokens per window.
        seed: Seed of the offset generator. Each dataloader worker seeds with `[seed, worker_id]`, so no two
            (seed, worker) pairs share a stream. Without workers the stream is that of worker 0.
    """

    def __init__(self, path: str | Path, window_length: int, seed: int) -> None:
        self.tokens = load_tokens(path)
        if len(self.tokens) <= window_length:
            raise ValueError(f'{path} has {len(self.tokens)} tokens, need more than {window_length}')
        self.window_length = window_length
        self.seed = seed

    def __iter__(self) -> Iterator[Sample]:
        worker = get_worker_info()
        rng = np.random.default_rng([self.seed, worker.id if worker is not None else 0])
        high = len(self.tokens) - self.window_length
        while True:
            for start in rng.integers(0, high, size=4096):
                yield _sample(self.tokens[start : start + self.window_length])


class EpochWindowDataset(IterableDataset[Sample]):
    """Endless passes over the non-overlapping windows of the file, each pass in a new random order.

    Unlike `RandomWindowDataset`, a pass reads every full window once, so
    `number of windows read / len(dataset.starts)` is the number of epochs. Without dataloader workers, or with
    one, no window is read twice before all have been read once. With `W` workers the dataloader takes batches
    from the workers in turn, so the passes of the workers end up to about `batch size x (W - 1)` windows apart.
    The tokens after the last full window are never read.

    Args:
        path: Token file.
        window_length: Tokens per window.
        seed: Seed of the orders. Dataloader workers share the orders and each takes every `num_workers`-th window.
    """

    def __init__(self, path: str | Path, window_length: int, seed: int) -> None:
        self.tokens = load_tokens(path)
        if len(self.tokens) < window_length:
            raise ValueError(f'{path} has {len(self.tokens)} tokens, need at least {window_length}')
        self.window_length = window_length
        self.seed = seed
        self.starts = np.arange(len(self.tokens) // window_length) * window_length

    def __iter__(self) -> Iterator[Sample]:
        worker = get_worker_info()
        rng = np.random.default_rng(self.seed)
        while True:
            order = rng.permutation(self.starts)
            if worker is not None:
                if len(order) < worker.num_workers:
                    # A worker with no window would spin forever instead of yielding.
                    raise ValueError(
                        f'{len(order)} windows cannot be split between {worker.num_workers} dataloader workers'
                    )
                order = order[worker.id :: worker.num_workers]
            for start in order:
                yield _sample(self.tokens[start : start + self.window_length])


class ContiguousWindowDataset(Dataset[Sample]):
    """Non-overlapping windows from the start of the file, used for evaluation.

    Args:
        path: Token file.
        window_length: Tokens per window.
        max_windows: Keep at most this many windows. `None` keeps all full windows.
    """

    def __init__(self, path: str | Path, window_length: int, max_windows: int | None = None) -> None:
        tokens = load_tokens(path)
        count = len(tokens) // window_length
        if max_windows is not None:
            count = min(count, max_windows)
        self.windows = tokens[: count * window_length].reshape(count, window_length)

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, index: int) -> Sample:
        return _sample(self.windows[index])
