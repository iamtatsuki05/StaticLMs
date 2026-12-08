"""GLUE results in W&B: one W&B run per (model, protocol, fine-tuning rate) of `staticlms_research.glue`'s results.

    python -m staticlms_research.glue_wandb RESULTS_DIR... --group p2-glue

Each W&B run holds, as summary values, the score of every result file (`glue/<task>/s<seed>`, the task's main metric
in percent, and `glue/mnli_mm/s<seed>`) and the scores over seeds (`glue/<task>` the median in percent, `glue/glue8`,
`glue/glue_l4`, `glue/seeds_min`), with the pretraining run, protocol, rate and settings in its config, so that a report
can draw the GLUE table. Scalars only: a W&B table would be uploaded as an artifact whose manifest names a local path.

An upload mirrors exactly the directories it is given: the summary of a W&B run is replaced by the scores of those
directories, so a rerun given only some of a run's directories removes the other tasks' and seeds' scores from it.
Give every directory of a pretraining run each time. The W&B run's id is derived from its key, so logging again, after more seeds or tasks, updates the
same run. W&B's entity and project come from `WANDB_ENTITY` and `WANDB_PROJECT`. Nothing of the machine is uploaded
(the settings of `log_runs`): no host name, git remote or commit, system statistics, metadata, console or code.
"""

import argparse
import hashlib
import json
import posixpath
import re
import statistics
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from staticlms_research.glue import glue_averages

ID_PREFIX = 'p2glue2-'
"""The prefix of a W&B run's id. W&B never reuses the id of a deleted run, and the first runs (`p2glue-`) were deleted
on 2026-12-04 because a table artifact's manifest held a local path."""

HUB_ID = re.compile(r'[A-Za-z0-9][\w.-]*/[\w.-]+')
"""A Hugging Face Hub id, `owner/name`."""


def normalized_model(model: str) -> str:
    """`model` as one spelling: a path relative to the run root (`./` and `x/../` resolved), or a Hub id.

    Raises:
        ValueError: An absolute path, one that leaves the run root, or neither a path under a directory nor a Hub id.
    """
    path = PurePosixPath(posixpath.normpath(model))
    if path.is_absolute() or path.parts[0] == '..':
        raise ValueError(f'model {model!r} must be relative to the run root or a Hub id; its path would go to W&B')
    if path.parts[0] != 'outputs' and not HUB_ID.fullmatch(str(path)):
        raise ValueError(f'model {model!r} is neither a run of the run root (outputs/<run>) nor a Hub id (owner/name)')
    return str(path)


def pretraining_run(model: str) -> str:
    """The pretraining run a normalized model is: the name of a run's output directory, or a Hub id as it is."""
    return PurePosixPath(model).name if model.startswith('outputs/') else model


@dataclass(frozen=True)
class GlueRun:
    """One W&B run: the results of one (model, variant, learning rate)."""

    id: str
    name: str
    config: dict[str, Any]
    summary: dict[str, float]


def glue_runs(directories: Sequence[Path]) -> list[GlueRun]:
    """The W&B runs of the result files in `directories`, each with the median over seeds of every task (in percent),
    GLUE-8 and GLUE-L4 when every task is in, and the fewest seeds of a task.

    Raises:
        ValueError: Two result files hold the same (model, variant, rate, task, seed), as when a directory is given
            twice; or a model is not a run-root path or a Hub id (`normalized_model`).
    """
    records: dict[tuple[str, str, float], list[dict[str, Any]]] = defaultdict(list)
    seen: dict[tuple[str, str, float, str, int], Path] = {}
    for directory in directories:
        for path in sorted(directory.glob('*_lr*_s*.json')):
            record = json.loads(path.read_text())
            record['model'] = normalized_model(record['model'])
            key = (record['model'], record['variant'], record['learning_rate'])
            result = (*key, record['task'], record['seed'])
            if result in seen:
                raise ValueError(f'{path} repeats the result of {seen[result]}: {result}')
            seen[result] = path
            records[key].append(record)
    runs = []
    for key, results in sorted(records.items()):
        model, variant, learning_rate = key
        results.sort(key=lambda record: (record['task'], record['seed']))
        by_task: dict[str, list[float]] = defaultdict(list)
        per_seed = {}
        for record in results:
            by_task[record['task']].append(record['main_score'])
            per_seed[f'glue/{record["task"]}/s{record["seed"]}'] = 100 * record['main_score']
            if 'accuracy_mismatched' in record['metrics']:
                per_seed[f'glue/mnli_mm/s{record["seed"]}'] = 100 * record['metrics']['accuracy_mismatched']
        medians = {task: statistics.median(scores) for task, scores in by_task.items()}
        summary = {f'glue/{task}': 100 * score for task, score in medians.items()}
        # MNLI's mismatched dev set; a held-out split has none.
        mismatched = [
            record['metrics']['accuracy_mismatched']
            for record in results
            if 'accuracy_mismatched' in record['metrics']
        ]
        if mismatched:
            summary['glue/mnli_mm'] = 100 * statistics.median(mismatched)
        summary |= {f'glue/{name}': value for name, value in glue_averages(medians).items()}
        summary['glue/seeds_min'] = min(len(scores) for scores in by_task.values())
        summary |= per_seed
        pretrained = pretraining_run(model)
        runs.append(
            GlueRun(
                id=f'{ID_PREFIX}{hashlib.sha256(json.dumps(key).encode()).hexdigest()[:16]}',
                name=f'glue_{pretrained}_{variant}_lr{learning_rate:g}',
                config={
                    'pretraining_run': pretrained,
                    'model': model,
                    'variant': variant,
                    'learning_rate': learning_rate,
                    'mode': results[0]['mode'],
                    **{
                        name: results[0].get(name)
                        for name in ('batch_size', 'pooling', 'holdout', 'max_train_examples')
                    },
                },
                summary=summary,
            )
        )
    return runs


def log_runs(runs: Sequence[GlueRun], group: str, **init: Any) -> None:
    """Log each run under its own id. The table and the scores are summary values, so logging again replaces them
    rather than adding a version to the history, and a score that is no longer computed is removed."""
    import wandb

    for run in runs:
        wandb_run = wandb.init(
            id=run.id,
            name=run.name,
            group=group,
            job_type='glue',
            config=run.config,
            resume='allow',
            # Nothing of the machine: no metadata, machine information, system statistics, git remote or commit,
            # console or code, and a fixed host name in place of the machine's.
            settings=wandb.Settings(
                x_disable_meta=True,
                x_disable_machine_info=True,
                x_disable_stats=True,
                disable_git=True,
                host='p2-glue',
                console='off',
                save_code=False,
                x_save_requirements=False,
            ),
            **init,
        )
        for stale in [
            key for key in list(wandb_run.summary.keys()) if key.startswith('glue/') and key not in run.summary
        ]:
            del wandb_run.summary[stale]
        wandb_run.summary.update(run.summary)
        wandb_run.finish()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        epilog='An upload mirrors exactly the directories given: a W&B run keeps only the scores found in them, so give '
        'every result directory of a pretraining run each time.',
    )
    parser.add_argument('directories', nargs='+', type=Path, help='Result directories of staticlms_research.glue.')
    parser.add_argument('--group', default='p2-glue', help='The W&B group of the runs.')
    args = parser.parse_args(argv)
    runs = glue_runs(args.directories)
    log_runs(runs, args.group)
    for run in runs:
        print(run.name, json.dumps({key: round(value, 2) for key, value in run.summary.items()}))


if __name__ == '__main__':
    main()
