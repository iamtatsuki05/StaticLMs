"""`tests/cli/distributed_worker.py` for `staticlms_research.train`, started by `torchrun` from
`test_research_distributed.py` / `test_research_deepspeed.py`."""

import sys
from pathlib import Path
from typing import Any

from staticlms_research.train import build_trainer, parse_arguments
from tests.cli.distributed_worker import main, run_workers

ROOT = Path(__file__).parents[2]


def run_research_workers(config: dict[str, Any], out: Path, nproc: int, num_batches: int) -> list[dict[str, Any]]:
    """`run_workers` with this file as the worker, which reads `tests` from the repository root and
    `staticlms_research` from research/."""
    return run_workers(
        config, out, nproc, num_batches, worker=__file__, pythonpath=(ROOT / 'src', ROOT, ROOT / 'research')
    )


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]), parse_arguments, build_trainer)
