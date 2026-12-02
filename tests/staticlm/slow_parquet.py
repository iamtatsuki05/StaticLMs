"""A parquet file that pyarrow reads in two ranges, behind an fsspec filesystem whose read ahead is slow.

pyarrow coalesces the reads of a parquet file into ranges of at most 32 MiB and reads the next range on its own
threads while the current one is scanned. `slow://<path>` reads the local file `<path>`, but a read made on such a
thread past the first `FAST_BYTES` lasts `SLOW_SECONDS`, as a read of a remote file can: a stream that stops in the
first range leaves it running. Importing this module registers the filesystem.
"""

import threading
import time
from pathlib import Path
from typing import Any

import fsspec
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from fsspec.implementations.local import LocalFileOpener, LocalFileSystem

from tests.staticlm.text_data import FIRST_WORD_ID

REPO_ROOT = Path(__file__).parents[2]
"""The directory a process must start in to import this module as `tests.staticlm.slow_parquet`."""
FAST_BYTES = 16 << 20
SLOW_SECONDS = 30.0
"""Longer than a process takes from the end of the stream to its exit, so the read is still running then."""
ROWS = 4000
ROWS_PER_GROUP = 100
FILLER_BYTES = 10_000
"""Random bytes next to each text: 4,000 rows of them make a file of about 40 MB, past the first 32 MiB range."""


class _SlowFile(LocalFileOpener):
    def read(self, *args: Any, **kwargs: Any) -> bytes:
        if threading.current_thread() is not threading.main_thread() and self.tell() >= FAST_BYTES:
            # Waking often makes a read still running when the interpreter finalizes take the GIL then.
            deadline = time.monotonic() + SLOW_SECONDS
            while time.monotonic() < deadline:
                time.sleep(0.01)
        return super().read(*args, **kwargs)


class _SlowFileSystem(LocalFileSystem):
    protocol = 'slow'

    @classmethod
    def _strip_protocol(cls, path: str) -> str:
        # datasets hands the file back as slow://tmp/..., without the root of the absolute path.
        return '/' + path.removeprefix('slow://').lstrip('/')

    def _open(self, path: str, mode: str = 'rb', **kwargs: Any) -> _SlowFile:
        return _SlowFile(self._strip_protocol(path), mode, fs=self, **kwargs)


fsspec.register_implementation('slow', _SlowFileSystem, clobber=True)


def write_parquet(path: Path, vocab_size: int) -> Path:
    """Write `ROWS` texts of 10 random words below `vocab_size`, each with `FILLER_BYTES` random bytes."""
    rng = np.random.default_rng(0)
    texts = [
        ' '.join(f'w{i - FIRST_WORD_ID}' for i in rng.integers(FIRST_WORD_ID, vocab_size, 10)) for _ in range(ROWS)
    ]
    filler = [rng.bytes(FILLER_BYTES) for _ in range(ROWS)]
    pq.write_table(pa.table({'text': texts, 'filler': filler}), path, row_group_size=ROWS_PER_GROUP)
    return path
