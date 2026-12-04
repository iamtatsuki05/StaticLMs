"""Compare two W&B runs of the same recipe step by step: the training loss, learning rate, gradient norm, dev loss and
in-training downstream scores, as a run resumed from checkpoints is checked against an unbroken one.

A step logged more than once (a run killed after it logged the step and resumed from an earlier checkpoint logs it
again) counts once, with its last value: the value of the run's surviving history. `relogged` says how many steps
that happened to.

Usage:
    python research/tools/compare_runs.py RUN_ID_A RUN_ID_B --project ENTITY/PROJECT
"""

import argparse
import json
import math
import re
from collections.abc import Iterable, Mapping
from typing import Any

COMPARED = re.compile(r'^(train/(loss|learning_rate|grad_norm)|eval/loss|eval/.*shot/.*|eval/.*probe.*)$')
"""The W&B keys compared: what a resumed run must continue, not its timings."""
STEP = 'train/global_step'


def series(rows: Iterable[Mapping[str, Any]]) -> tuple[dict[str, dict[int, float]], dict[str, int]]:
    """`{key: {step: last value}}` of the compared keys of a run's history rows, and how many steps of each key were
    logged more than once."""
    values: dict[str, dict[int, float]] = {}
    relogged: dict[str, int] = {}
    for row in rows:
        step = row.get(STEP)
        if step is None:
            continue
        for key, value in row.items():
            if not COMPARED.match(key) or not isinstance(value, int | float) or isinstance(value, bool):
                continue
            steps = values.setdefault(key, {})
            if int(step) in steps:
                relogged[key] = relogged.get(key, 0) + 1
            steps[int(step)] = float(value)
    return values, relogged


def compare(rows_a: Iterable[Mapping[str, Any]], rows_b: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """One entry per compared key of either run: the steps each logged, the steps only one logged, the largest
    absolute difference at the steps both logged and the first step where the values differ."""
    a, relogged_a = series(rows_a)
    b, relogged_b = series(rows_b)
    report = []
    for key in sorted(set(a) | set(b)):
        steps_a, steps_b = a.get(key, {}), b.get(key, {})
        shared = sorted(set(steps_a) & set(steps_b))
        differing = [step for step in shared if steps_a[step] != steps_b[step]]
        diffs = [abs(steps_a[step] - steps_b[step]) for step in shared]
        report.append(
            {
                'key': key,
                'steps_a': len(steps_a),
                'steps_b': len(steps_b),
                'only_a': sorted(set(steps_a) - set(steps_b)),
                'only_b': sorted(set(steps_b) - set(steps_a)),
                'max_abs_diff': max(diffs, default=math.nan),
                'first_differing_step': differing[0] if differing else None,
                'last_a': steps_a[max(steps_a)] if steps_a else None,
                'last_b': steps_b[max(steps_b)] if steps_b else None,
                'relogged_a': relogged_a.get(key, 0),
                'relogged_b': relogged_b.get(key, 0),
            }
        )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('run_a')
    parser.add_argument('run_b')
    parser.add_argument('--project', required=True, help='the W&B project of both runs, as ENTITY/PROJECT')
    args = parser.parse_args()
    import wandb  # the wandb extra

    api = wandb.Api(timeout=120)
    histories = [list(api.run(f'{args.project}/{run}').scan_history()) for run in (args.run_a, args.run_b)]
    for entry in compare(*histories):
        print(json.dumps(entry))


if __name__ == '__main__':
    main()
