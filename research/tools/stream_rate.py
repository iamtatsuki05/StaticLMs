"""How fast a mixture of streamed sources delivers blocks on this machine's CPUs, without training:

    python research/tools/stream_rate.py SOURCES.yaml OUT.json --workers 4 --seconds 300 [--exclude_ids IDS.txt]

SOURCES.yaml holds `train_sources` and `train_source_weights` (as `research/tools/fineweb_crawls.py` writes them).
The stream reads remote files by row groups (download false), with `--workers` tokenizing processes, the potion-base-8M
tokenizer and blocks of `--block_size` (512). After `--warmup` seconds it counts the blocks taken for `--seconds` and
writes the rate, the largest resident memory of this process and of a tokenizing process, the blocks by source and the
excluded ids found to OUT.json.
"""

import argparse
import json
import tempfile
import time
from pathlib import Path
from typing import NamedTuple

import psutil
import yaml
from transformers import AutoTokenizer

from staticlms.cli.train import read_exclude_ids
from staticlms.sources import SourceStream, build_sources

STATIC = 'minishlab/potion-base-8M'
STATIC_REVISION = 'bf8b056651a2c21b8d2565580b8569da283cab23'


class Memory(NamedTuple):
    """Resident memory in bytes, sampled: this process, its largest child process (a tokenizing process; the
    forkserver is small), and the sum over this process and all children, an upper bound since pages that the
    forkserver's children share are counted once per process."""

    main: int = 0
    child: int = 0
    total: int = 0

    @staticmethod
    def now() -> 'Memory':
        this = psutil.Process()
        children = []
        for child in this.children(recursive=True):
            try:
                children.append(child.memory_info().rss)
            except psutil.NoSuchProcess:
                continue
        main = this.memory_info().rss
        return Memory(main, max(children, default=0), main + sum(children))

    def max(self, other: 'Memory') -> 'Memory':
        return Memory(*map(max, self, other))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('sources', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--workers', type=int, required=True)
    parser.add_argument('--seconds', type=float, default=300.0)
    parser.add_argument('--warmup', type=float, default=120.0)
    parser.add_argument('--exclude_ids')
    parser.add_argument('--window_units', type=int, default=1)
    parser.add_argument('--block_size', type=int, default=512)
    args = parser.parse_args(argv)
    config = yaml.safe_load(args.sources.read_text())
    started = time.monotonic()
    built = build_sources(config['train_sources'], config.get('train_source_weights'))
    listing = time.monotonic() - started
    tokenizer = AutoTokenizer.from_pretrained(STATIC, revision=STATIC_REVISION)
    with tempfile.TemporaryDirectory() as record:
        stream = SourceStream(
            built,
            tokenizer,
            args.block_size,
            True,
            seed=0,
            record_dir=Path(record),
            workers=args.workers,
            download=False,
            exclude_ids=read_exclude_ids(args.exclude_ids),
            window_units=args.window_units,
        )
        blocks = 0
        iterator = iter(stream)
        try:
            start = time.monotonic()
            counting_from = None
            first_block = None
            largest, sampled = Memory(), 0.0
            for _ in iterator:
                now = time.monotonic()
                if now - sampled >= 5:
                    largest, sampled = largest.max(Memory.now()), now
                if first_block is None:
                    first_block = now - start
                if counting_from is None and now - start >= args.warmup:
                    counting_from, blocks = now, 0
                blocks += 1
                if counting_from is not None and now - counting_from >= args.seconds:
                    break
            seconds = time.monotonic() - (counting_from or start)
        finally:
            iterator.close()
        result = {
            'sources': len(built),
            'files': sum(len(source.files) for source in built),
            'listing_seconds': listing,
            'workers': args.workers,
            'window_units': args.window_units,
            'warmup_seconds': args.warmup,
            'seconds': seconds,
            'block_size': args.block_size,
            'blocks': blocks,
            'tokens_per_second': blocks * args.block_size / seconds,
            'first_block_seconds': first_block,
            'max_rss_gib_main': largest.main / 2**30,
            'max_rss_gib_one_child': largest.child / 2**30,
            'max_rss_gib_all': largest.total / 2**30,
            'excluded_found': stream.excluded_documents(),
        }
    args.out.write_text(json.dumps(result, indent=1) + '\n')
    print(json.dumps({key: value for key, value in result.items() if key != 'excluded_found'}, indent=1))


if __name__ == '__main__':
    main()
