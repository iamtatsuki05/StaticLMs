"""Synchronous single-threaded Parquet reader for `datasets` streaming (`data_files` only).

`datasets` streams Parquet files via `pyarrow.dataset.Fragment.to_batches` over a Python file object (`fsspec` for
`hf://`), which spawns background C++ read-ahead and decode threads. Stopping an iterator early (`take`, as in
`max_train_samples` and `max_eval_samples`) does not join those threads; if one touches the Python file object during
interpreter finalization, CPython aborts (`Fatal Python error: PyGILState_Release` or `terminate called without an
active exception`) or hangs on Python 3.13+. `SynchronousParquet` reads row groups on the iterating thread via
`pyarrow.parquet.ParquetFile(..., pre_buffer=False)` with `use_threads=False` and closes the file deterministically.
"""

from collections.abc import Iterator
from itertools import chain

import pyarrow as pa
import pyarrow.parquet as pq
from datasets.builder import Key
from datasets.packaged_modules.parquet.parquet import Parquet


class SynchronousParquet(Parquet):
    """`datasets`' parquet builder for `data_files` alone: the same rows, the same shards (row groups)."""

    def _generate_tables(
        self, files: list[str], row_groups_list: list[tuple[int, ...] | None]
    ) -> Iterator[tuple[Key, pa.Table]]:
        for file_idx, (file, row_groups) in enumerate(zip(files, row_groups_list, strict=True)):
            # datasets replaces this module's `open` with its streaming `xopen`, as for its own builders.
            with open(file, 'rb') as f, pq.ParquetFile(f, pre_buffer=False) as parquet_file:
                groups = range(parquet_file.num_row_groups) if row_groups is None else row_groups
                batch_size = next(
                    (
                        parquet_file.metadata.row_group(g).num_rows
                        for g in groups
                        if parquet_file.metadata.row_group(g).num_rows > 0
                    ),
                    0,
                )
                if batch_size == 0:
                    continue
                # One row group at a time, as datasets' scan cuts its batches.
                batches = chain.from_iterable(
                    parquet_file.iter_batches(batch_size=batch_size, row_groups=[group], use_threads=False)
                    for group in groups
                )
                for batch_idx, batch in enumerate(batches):
                    yield Key(file_idx, batch_idx), self._cast_table(pa.Table.from_batches([batch]))
