"""Collect the finished runs of a run root into one CSV table for a paper's figure scripts.

    python -m staticlm_research.export RUN_ROOT PAPER_DIR --name p1_grid [--runs 'p1_*']

reads every `RUN_ROOT/outputs/<run>/` that matches `--runs` and has `eval.json` and writes
`PAPER_DIR/data/<name>.csv`, one row per run: the run's flags that set its shape and recipe, its parameters by part
(read from the saved weights), tokens seen, training time and rate, peak GPU memory, GPU, dev CE, every downstream
score (`downstream*.json`, columns `<task>_<shots>shot/<metric>`), the W&B run id and the code commit.

The run directory is the layout of the run root's runner: `run_record.txt` (`key=value` lines with `args`, `gpu`,
`commit`), `run_stats.json`, `train.log`, `eval.json`, `model.safetensors`.
"""

import argparse
import ast
import csv
import json
import re
from pathlib import Path
from typing import Any

from safetensors import safe_open

FLAGS = (
    'text_config_overrides',
    'config_name',
    'config_overrides',
    'learning_rate',
    'max_steps',
    'per_device_train_batch_size',
    'gradient_accumulation_steps',
    'warmup_steps',
    'lr_scheduler_type',
    'max_train_samples',
    'seed',
)
PARTS = {'input': ('model.input_embedding',), 'position': ('.wpe.',), 'output': ('lm_head',)}
FROZEN = ('static_table',)


def parameters_by_part(weights: Path) -> dict[str, int]:
    """Element counts of the saved tensors: `params_frozen` (the static table), `params_input`, `params_position`,
    `params_output`, and `params_body` for the rest, with `params_trainable` their sum without the frozen table."""
    counts = dict.fromkeys(('frozen', 'input', 'position', 'body', 'output'), 0)
    with safe_open(str(weights), framework='numpy') as tensors:
        for key in tensors.keys():  # noqa: SIM118  safe_open is not a mapping
            size = 1
            for dim in tensors.get_slice(key).get_shape():
                size *= dim
            part = next((name for name, marks in PARTS.items() if any(mark in key for mark in marks)), 'body')
            counts['frozen' if any(mark in key for mark in FROZEN) else part] += size
    counts['trainable'] = sum(counts[part] for part in ('input', 'position', 'body', 'output'))
    return {f'params_{part}': count for part, count in counts.items()}


def flag_values(args: str) -> dict[str, str]:
    """The last value of each of `FLAGS` in a flag string (a later flag overrides an earlier one)."""
    values: dict[str, str] = {}
    for name in FLAGS:
        found = re.findall(rf'--{name} (\S+)', args)
        if found:
            values[name] = found[-1]
    return values


def train_logs(log: str) -> list[dict[str, Any]]:
    """The Trainer's log dicts in a training log."""
    logs = []
    for chunk in re.findall(r"\{'[^{}\n]*\}", log):
        try:
            entry = ast.literal_eval(chunk)
        except (ValueError, SyntaxError):
            continue
        if isinstance(entry, dict):
            logs.append(entry)
    return logs


def downstream_scores(out: Path) -> dict[str, float]:
    scores: dict[str, float] = {}
    for path in sorted(out.glob('downstream*.json')):
        for task, metrics in json.loads(path.read_text())['tasks'].items():
            scores |= {f'{task}/{metric}': value for metric, value in metrics.items() if metric != 'seconds'}
    return scores


def row(out: Path) -> dict[str, Any]:
    record = dict(line.split('=', 1) for line in (out / 'run_record.txt').read_text().splitlines() if '=' in line)
    stats = json.loads((out / 'run_stats.json').read_text())
    dev = json.loads((out / 'eval.json').read_text())
    logs = train_logs((out / 'train.log').read_text(errors='replace'))
    rates = [float(entry['tokens_per_second']) for entry in logs if 'tokens_per_second' in entry]
    memory = [float(entry['max_memory_allocated_gib']) for entry in logs if 'max_memory_allocated_gib' in entry]
    return {
        'run': out.name,
        'group': record.get('group'),
        **flag_values(record.get('args', '')),
        **parameters_by_part(out / 'model.safetensors'),
        'steps': stats.get('steps'),
        'tokens_seen': stats.get('tokens_seen'),
        'train_runtime_sec': stats.get('train_runtime_sec'),
        # Without the first logged interval, which holds torch.compile's warm-up.
        'tokens_per_sec_steady': sum(rates[1:]) / len(rates[1:]) if len(rates) > 1 else None,
        'max_memory_allocated_gib': max(memory, default=None),
        'gpu': record.get('gpu'),
        'dev_ce': dev['metrics']['ce']['mean'],
        'dev_ce_ci_low': dev['metrics']['ce']['ci_low'],
        'dev_ce_ci_high': dev['metrics']['ce']['ci_high'],
        'dev_tokens': dev['num_blocks'] * (dev['block_size'] - 1),
        **downstream_scores(out),
        'wandb_run_id': stats.get('wandb_run_id'),
        'code_commit': record.get('commit'),
    }


def export(root: Path, paper_dir: Path, name: str, runs: str = '*') -> Path:
    """Write the table and return its path. Raises if no finished run matches."""
    outputs = sorted(out for out in (root / 'outputs').glob(runs) if (out / 'eval.json').is_file())
    if not outputs:
        raise SystemExit(f'no finished run matches {runs!r} in {root / "outputs"}')
    rows = [row(out) for out in outputs]
    columns = list(dict.fromkeys(column for r in rows for column in r))
    path = paper_dir / 'data' / f'{name}.csv'
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='') as file:
        writer = csv.DictWriter(file, columns)
        writer.writeheader()
        writer.writerows(rows)
    print(f'{len(rows)} runs -> {path}')
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('root', type=Path, help='The run root (with outputs/).')
    parser.add_argument('paper_dir', type=Path, help='The paper directory; the table goes to its data/.')
    parser.add_argument('--name', required=True, help='File name of the table, without .csv.')
    parser.add_argument('--runs', default='*', help='Glob of run names (default: every finished run).')
    args = parser.parse_args()
    export(args.root, args.paper_dir, args.name, args.runs)


if __name__ == '__main__':
    main()
