"""GLUE results in W&B: one W&B run per (model, protocol, fine-tuning rate) of `staticlm_research.glue`'s results.

    python -m staticlm_research.glue_wandb RESULTS_DIR... --group p2-glue

Each W&B run holds a table `glue/results` with one row per (task, seed) result file (its metrics, the pretraining run
it fine-tuned, the settings) and the summary scores of `glue.table` (`glue/<task>` the median over seeds in percent,
`glue/glue8`, `glue/glue_l4`), with the pretraining run, protocol and rate in its config, so that a report can draw
the GLUE table. The W&B run's id is derived from its key, so logging again, after more seeds or tasks, updates the
same run. W&B's entity and project come from `WANDB_ENTITY` and `WANDB_PROJECT`; no system metadata, console or code is
uploaded.
"""

import argparse
import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from staticlm_research.glue import table

COLUMNS = (
    'task',
    'seed',
    'main_metric',
    'main_score',
    'metrics',
    'pretraining_run',
    'model',
    'variant',
    'mode',
    'learning_rate',
    'batch_size',
    'pooling',
    'holdout',
    'epochs',
    'max_train_examples',
    'train_examples',
    'steps',
    'seconds',
    'device',
)


def row_of(record: dict[str, Any]) -> list[Any]:
    """A result file's row of `glue/results`; its metrics as JSON, since their names differ by task."""
    return [json.dumps(record['metrics']) if column == 'metrics' else record.get(column) for column in COLUMNS]


def pretraining_run(model: str) -> str:
    """The pretraining run a model is: the name of a run's output directory, or a Hub id as it is."""
    return Path(model).name if model.startswith('outputs/') else model


@dataclass(frozen=True)
class GlueRun:
    """One W&B run: the results of one (model, variant, learning rate)."""

    id: str
    name: str
    config: dict[str, Any]
    summary: dict[str, float]
    rows: list[list[Any]]


def glue_runs(directories: Sequence[Path]) -> list[GlueRun]:
    """The W&B runs of the result files in `directories`, with the summaries of `glue.table`."""
    records: dict[tuple[str, str, float], list[dict[str, Any]]] = {}
    for directory in directories:
        for path in sorted(directory.glob('*_lr*_s*.json')):
            record = json.loads(path.read_text())
            records.setdefault((record['model'], record['variant'], record['learning_rate']), []).append(record)
    runs = []
    for row in table(directories):
        key = (row['model'], row['variant'], row['learning_rate'])
        results = sorted(records[key], key=lambda record: (record['task'], record['seed']))
        pretrained = pretraining_run(row['model'])
        summary = {f'glue/{task}': score for task, score in row['scores'].items()}
        summary |= {f'glue/{name}': row[name] for name in ('glue8', 'glue_l4') if name in row}
        summary['glue/seeds_min'] = min(row['seeds'].values())
        digest = hashlib.sha256(json.dumps(key).encode()).hexdigest()[:16]
        runs.append(
            GlueRun(
                id=f'p2glue-{digest}',
                name=f'glue_{pretrained}_{row["variant"]}_lr{row["learning_rate"]:g}',
                config={
                    'pretraining_run': pretrained,
                    'model': row['model'],
                    'variant': row['variant'],
                    'learning_rate': row['learning_rate'],
                    'mode': results[0]['mode'],
                },
                summary=summary,
                rows=[row_of(record | {'pretraining_run': pretrained}) for record in results],
            )
        )
    return runs


def log_runs(runs: Sequence[GlueRun], group: str) -> None:
    import wandb

    settings = wandb.Settings(x_disable_meta=True, console='off', save_code=False, x_save_requirements=False)
    for run in runs:
        wandb_run = wandb.init(
            id=run.id,
            name=run.name,
            group=group,
            job_type='glue',
            config=run.config,
            resume='allow',
            settings=settings,
        )
        wandb_run.log({'glue/results': wandb.Table(columns=list(COLUMNS), data=run.rows)})
        wandb_run.summary.update(run.summary)
        wandb_run.finish()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('directories', nargs='+', type=Path)
    parser.add_argument('--group', default='p2-glue', help='The W&B group of the runs.')
    args = parser.parse_args(argv)
    runs = glue_runs(args.directories)
    log_runs(runs, args.group)
    for run in runs:
        print(run.name, json.dumps({key: round(value, 2) for key, value in run.summary.items()}))


if __name__ == '__main__':
    main()
