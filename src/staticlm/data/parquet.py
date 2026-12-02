"""Stream a parquet file as `datasets` does, reading it on the thread that iterates.

`datasets` scans each file with `pyarrow.dataset.Fragment.to_batches` on the Python file object it opened (fsspec's
for `hf://`). pyarrow then reads the coming part of the file and decodes it on its own threads, and a stream that
stops part way (`take`, as `max_eval_samples` and `max_train_samples` do) leaves them running: closing the scan does
not wait for all of them. One still in a read, or dropping the last reference to the file, when the interpreter
finalizes calls into Python then; CPython ends the thread inside pyarrow's C++ and the process aborts
(`Fatal Python error: PyGILState_Release`, or `terminate called without an active exception`), or, from Python
3.13, hangs. `SynchronousParquet` reads with `pyarrow.parquet.ParquetFile` without pre-buffering or threads, so every
read happens while the stream is iterated, and the file is closed when it stops.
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
                if not groups:
                    continue
                # One row group at a time, as datasets' scan cuts its batches.
                batch_size = parquet_file.metadata.row_group(groups[0]).num_rows
                batches = chain.from_iterable(
                    parquet_file.iter_batches(batch_size=batch_size, row_groups=[group], use_threads=False)
                    for group in groups
                )
                for batch_idx, batch in enumerate(batches):
                    yield Key(file_idx, batch_idx), self._cast_table(pa.Table.from_batches([batch]))
