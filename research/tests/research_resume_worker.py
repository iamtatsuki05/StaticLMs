"""One process of a DDP run of `staticlm_research.train.train`, started by `torchrun` from `test_time_limit.py`.

Usage: `torchrun --nproc_per_node N research_resume_worker.py CONFIG_JSON OUT_DIR SKEWED`. With SKEWED 1, the time
limit's clock of rank 0 ticks one second each time it is read and the other ranks' clocks stand still, so only rank 0
would stop. Each rank writes `OUT_DIR/rank<k>.json` with the loss, rate and dev loss it logged, by step.
"""

import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch

import staticlm_research.train as module
from staticlm_research.trainer import ResearchTrainer
from tests.cli.distributed_worker import run_workers

ROOT = Path(__file__).parents[2]
KEYS = ('loss', 'learning_rate', 'grad_norm', 'eval_loss')


def run_resume_workers(config: dict[str, Any], out: Path, nproc: int, skewed: bool) -> list[dict[str, Any]]:
    return run_workers(config, out, nproc, int(skewed), worker=__file__, pythonpath=(ROOT, ROOT / 'research'))


def main(config_path: str, out_dir: str, skewed: str) -> None:
    rank = int(os.environ['RANK'])
    module.ABSENT_WAIT = 0.0  # as the tests' conftest sets it
    if skewed == '1':
        ticks = iter(range(10**6))
        clock = (lambda: float(next(ticks))) if rank == 0 else (lambda: 0.0)
        module.time = SimpleNamespace(monotonic=clock, sleep=lambda s: None)  # type: ignore[assignment]
    logged: list[list[Any]] = []
    log = ResearchTrainer.log

    def recording(self: ResearchTrainer, entry: dict[str, float], start_time: float | None = None) -> None:
        if picked := {key: entry[key] for key in KEYS if key in entry}:
            logged.append([self.state.global_step, picked])
        log(self, entry, start_time)

    ResearchTrainer.log = recording  # type: ignore[method-assign,assignment]
    module.train(module.parse_arguments([config_path]))
    (Path(out_dir) / f'rank{rank}.json').write_text(json.dumps({'logs': logged}))
    if torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], sys.argv[3])
