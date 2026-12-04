"""The flagship's streamed sources: every crawl of FineWeb's whole dataset, weighted by its size on the Hub.

    python research/tools/fineweb_crawls.py OUT.yaml [--revision COMMIT]

Writes `train_sources` (one source a crawl, `CC-MAIN-...=hf://datasets/HuggingFaceFW/fineweb@COMMIT/data/<crawl>/*.parquet`,
its files read from the first in name order) and `train_source_weights` (each crawl's bytes on the Hub in GB,
rounded, at least 1), plus a comment with the revision, the crawl count and the total size, to merge into a train
config. The grid's samples and the dev set are random subsets of the whole dataset, so their documents are spread over
the crawls in proportion to the crawls' sizes; weighting by size gives the stream the same distribution. The revision
is pinned (the default is the dataset's current commit), so that a resumed run reads the files it started with.
"""

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import yaml
from huggingface_hub import HfApi

REPOSITORY = 'HuggingFaceFW/fineweb'


def crawl_sizes(revision: str) -> dict[str, int]:
    """Bytes of the Parquet files under `data/<crawl>/` at `revision`, by crawl."""
    sizes: dict[str, int] = defaultdict(int)
    for entry in HfApi().list_repo_tree(
        REPOSITORY, path_in_repo='data', recursive=True, repo_type='dataset', revision=revision
    ):
        parts = entry.path.split('/')
        if len(parts) == 3 and parts[2].endswith('.parquet'):
            sizes[parts[1]] += getattr(entry, 'size', 0) or 0
    return dict(sorted(sizes.items()))


def sources(sizes: dict[str, int], revision: str) -> dict[str, list[str] | list[int]]:
    return {
        'train_sources': [f'{crawl}=hf://datasets/{REPOSITORY}@{revision}/data/{crawl}/*.parquet' for crawl in sizes],
        'train_source_weights': [max(1, round(size / 1e9)) for size in sizes.values()],
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('out', type=Path)
    parser.add_argument('--revision', help='A commit of the dataset; its current one by default.')
    args = parser.parse_args(argv)
    revision = args.revision or HfApi().dataset_info(REPOSITORY).sha
    assert revision is not None
    sizes = crawl_sizes(revision)
    if not sizes:
        sys.exit(f'no crawl under data/ of {REPOSITORY} at {revision}')
    header = (
        f'# {REPOSITORY} at {revision}: {len(sizes)} crawls, {sum(sizes.values()) / 1e12:.2f} TB of Parquet; weights '
        'are GB on the Hub (research/tools/fineweb_crawls.py)\n'
    )
    args.out.write_text(header + yaml.safe_dump(sources(sizes, revision), sort_keys=False, width=200))
    print(header.strip())


if __name__ == '__main__':
    main()
