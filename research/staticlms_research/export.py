"""Collect the finished runs of a run root into one CSV table for a paper's figure scripts.

    python -m staticlms_research.export RUN_ROOT PAPER_DIR --name p1_grid [--runs 'p1_*']

reads every `RUN_ROOT/outputs/<run>/` that matches `--runs` and has `eval.json` and writes
`PAPER_DIR/data/<name>.csv`, one row per run: its family in the grid's run names (`family`, with the family's
`family_note` of `staticlms_research.scaling.FAMILIES`), the run's flags that set its shape and recipe, its parameters by part
(read from the saved weights), tokens seen, training time and rate, peak GPU memory, GPU, dev CE, every downstream
score (`downstream*.json`, columns `<task>_<shots>shot/<metric>`), every analysis run on the saved model
(`analysis_*.json` of `staticlms_research.analyses`, columns `<analysis>/<metric>`), the W&B run id, and the Slurm jobs and code
commits of all its jobs. A run split into jobs by `max_train_hours` counts the training time and the rate over all
of them.

The run directory is the layout of the run root's runner: `run_record.txt` (`key=value` lines with `args`, `gpu`,
`commit`, `job`; one block per job), `stages.txt` (`train_start` and `train_end` per job), `run_stats.json`, `train.log`
(all jobs), `eval.json`, and `model.safetensors` or, when the weights were not kept, `params_by_part.json`.
"""

import argparse
import ast
import csv
import json
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from safetensors import safe_open

from staticlms_research.scaling import FAMILIES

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
    'lr_scheduler_kwargs',
    'adam_beta1',
    'adam_beta2',
    'weight_decay',
    'max_grad_norm',
    'max_train_samples',
    'seed',
    'data_seed',
    'input_lr_multiplier',
    'static_model_name_or_path',
    'output_static_model_name_or_path',
    'tokenizer_name_or_path',
)
"""The flags a run's row carries: with `config_overrides` and `config_name`, they tell the families of the grid apart
(a table of its own, a separate output table, a rate of the input layer, a data order)."""
PARTS = {'input': ('model.input_embedding',), 'position': ('.wpe.',), 'output': ('lm_head',)}
FROZEN = ('static_table',)
FIXED = ('.positions.table', '.wpe.table')
"""Saved buffers that are neither trained nor a static table: the fixed sinusoids of `lfm2_sinusoidal` and
`gpt2_sinusoidal`."""
RUN_FAMILY = re.compile(r'_(?P<family>[a-z0-9-]+)_S[0-9]+_')
"""The family label in a grid run's name (`staticlms_research.scaling`)."""


def parameters_by_part(weights: Path) -> dict[str, int]:
    """Element counts of the saved tensors: `params_frozen` (the static table), `params_input`, `params_position`,
    `params_output`, and `params_body` for the rest, with `params_trainable` their sum without the frozen table."""
    counts = dict.fromkeys(('frozen', 'input', 'position', 'body', 'output'), 0)
    with safe_open(str(weights), framework='numpy') as tensors:
        for key in tensors.keys():  # noqa: SIM118  safe_open is not a mapping
            # An integer tensor is a buffer, not a parameter: the token-to-row map of a partly learned input.
            if tensors.get_slice(key).get_dtype().startswith(('I', 'U')) or key.endswith(FIXED):
                continue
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
    """The scores of the final downstream evaluations; a check run on a subset (`--limit`) is left out."""
    scores: dict[str, float] = {}
    for path in sorted(out.glob('downstream*.json')):
        result = json.loads(path.read_text())
        if result.get('limit') is not None:
            continue
        for task, metrics in result['tasks'].items():
            scores |= {f'{task}/{metric}': value for metric, value in metrics.items() if metric != 'seconds'}
    return scores


def analysis_metrics(out: Path) -> dict[str, Any]:
    """The metrics of the analyses run on the saved model (`staticlms_research.analyses`), and beside them the
    conditions each was measured under (`<analysis>/conditions/<name>`: the CPU, the CPUs it could use, the load, the
    versions, the protocol), so that times from different machines or protocols do not pass for one column; one that
    does not apply to the run has none."""
    metrics: dict[str, Any] = {}
    for path in sorted(out.glob('analysis_*.json')):
        result = json.loads(path.read_text())
        if not result['metrics']:
            continue
        analysis = result['analysis']
        metrics |= {f'{analysis}/{name}': value for name, value in result['metrics'].items()}
        metrics |= {
            f'{analysis}/conditions/{name}': value if isinstance(value, str | int | float) else json.dumps(value)
            for name, value in result['conditions'].items()
        }
    return metrics


JOB_START = re.compile(r'^=== job \S+ start$')
"""The line the run root's runner writes to `train.log` before each job's training."""


def job_segments(out: Path) -> dict[str, Any]:
    """The training time, rates and records of a run summed or listed over its jobs: a run split by
    `max_train_hours` appends each job's lines to `stages.txt`, `train.log` and `run_record.txt`.

    A job the scheduler killed in training has a `train_start` without `train_end` and no `train_runtime`: its time
    is left out (`killed_jobs` counts it), and the pairing of the other jobs' starts and ends is kept. The first
    logged interval of each job (torch.compile's warm-up) and the interval after an in-training downstream
    evaluation (whose time falls into it) are left out of the rate. The intervals hold the same number of tokens, so
    the rate over them is the harmonic mean of their rates."""
    wall, killed, start = 0.0, 0, None
    for line in (out / 'stages.txt').read_text().splitlines():
        fields = line.split()
        if len(fields) != 2:
            continue
        if fields[0] == 'job_start':
            killed += start is not None
            start = None
        elif fields[0] == 'train_start':
            start = float(fields[1])
        elif fields[0] == 'train_end' and start is not None:
            wall += float(fields[1]) - start
            start = None
    rates: list[float] = []
    runtime, memory = 0.0, []
    skip = True
    for line in (out / 'train.log').read_text(errors='replace').splitlines():
        if JOB_START.match(line):
            skip = True
            continue
        for entry in train_logs(line):
            if 'train_runtime' in entry:
                runtime += float(entry['train_runtime'])
                skip = True
            elif 'eval_downstream_seconds' in entry:
                skip = True
            elif 'tokens_per_second' in entry:
                if not skip:
                    rates.append(float(entry['tokens_per_second']))
                skip = False
            if 'max_memory_allocated_gib' in entry:
                memory.append(float(entry['max_memory_allocated_gib']))
    lines = (out / 'run_record.txt').read_text().splitlines()
    commits = list(dict.fromkeys(line.split('=', 1)[1] for line in lines if line.startswith('commit=')))
    jobs = [line.split('=', 1)[1] for line in lines if line.startswith('job=')]
    return {
        'jobs': len(jobs),
        'killed_jobs': killed,
        'train_wall_sec': wall,
        'train_runtime_sec': runtime,
        'tokens_per_sec_steady': len(rates) / sum(1 / rate for rate in rates) if rates else None,
        'max_memory_allocated_gib': max(memory, default=None),
        'slurm_job_ids': ';'.join(jobs),
        'code_commits': ';'.join(commits),
    }


def data_input_kind(out: Path, record: dict[str, str]) -> str:
    """`token_blocks` when the run read token block directories (by a flag or in its train config file), else
    `text`; the config path is relative to the run root, the parent of `outputs/`."""
    config = out.parent.parent / record.get('train_config', '')
    in_config = config.is_file() and re.search(r'^train_blocks:', config.read_text(), re.MULTILINE) is not None
    return 'token_blocks' if '--train_blocks' in record.get('args', '') or in_config else 'text'


def run_summary_row(out: Path) -> dict[str, Any]:
    record = dict(line.split('=', 1) for line in (out / 'run_record.txt').read_text().splitlines() if '=' in line)
    stats = json.loads((out / 'run_stats.json').read_text())
    dev = json.loads((out / 'eval.json').read_text())
    weights = out / 'model.safetensors'
    # A run whose weights were not kept leaves its counts in params_by_part.json.
    params = parameters_by_part(weights) if weights.exists() else json.loads((out / 'params_by_part.json').read_text())
    match = RUN_FAMILY.search(out.name)
    family = match['family'] if match and match['family'] in FAMILIES else None
    return {
        'run': out.name,
        'group': record.get('group'),
        'family': family,
        'family_note': FAMILIES[family].note if family else None,
        # Runs on token block directories are not bit-identical to runs on the text's datasets cache.
        'data': data_input_kind(out, record),
        **flag_values(record.get('args', '')),
        **params,
        'steps': stats.get('steps'),
        'tokens_seen': stats.get('tokens_seen'),
        **job_segments(out),
        'gpu': record.get('gpu'),
        'dev_ce': dev['metrics']['ce']['mean'],
        'dev_ce_ci_low': dev['metrics']['ce']['ci_low'],
        'dev_ce_ci_high': dev['metrics']['ce']['ci_high'],
        'dev_tokens': dev['num_blocks'] * (dev['block_size'] - 1),
        **downstream_scores(out),
        **analysis_metrics(out),
        'wandb_run_id': stats.get('wandb_run_id'),
    }


def characters_columns(out: Path, characters: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """`bits_per_character`, `scored_characters` and `vocab_sha256` of a run, from the one count
    (`staticlms_research.characters`) made with the run's tokenizer on the blocks its `eval.json` scored.

    Raises:
        ValueError: Not exactly one such count.
    """
    # Imported here: they load transformers and datasets, which a table without the column does not need.
    from transformers import AutoTokenizer

    from staticlms.data import vocabulary_sha256
    from staticlms_research.characters import bits_per_character, scored_on

    vocabulary = vocabulary_sha256(AutoTokenizer.from_pretrained(out))
    evaluation = json.loads((out / 'eval.json').read_text())
    counts = [count for count in characters if count['vocab_sha256'] == vocabulary and scored_on(evaluation, count)]
    if len(counts) != 1:
        raise ValueError(
            f'{out.name}: {len(counts)} character counts were made with its tokenizer (vocabulary {vocabulary[:12]}) '
            'on the blocks it scored; give exactly one'
        )
    return {
        'bits_per_character': bits_per_character(evaluation, counts[0]),
        'scored_characters': counts[0]['scored_characters'],
        'vocab_sha256': vocabulary,
    }


def export(root: Path, paper_dir: Path, name: str, runs: str = '*', characters: Sequence[dict[str, Any]] = ()) -> Path:
    """Write the table and return its path; with `characters` (counts of `staticlms_research.characters`, one per
    tokenizer), the columns of `characters_columns` too. Raises if no finished run matches."""
    outputs = sorted(out for out in (root / 'outputs').glob(runs) if (out / 'eval.json').is_file())
    if not outputs:
        raise SystemExit(f'no finished run matches {runs!r} in {root / "outputs"}')
    rows = [run_summary_row(out) | (characters_columns(out, characters) if characters else {}) for out in outputs]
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
    parser.add_argument(
        '--characters',
        type=Path,
        nargs='+',
        default=[],
        help='Character counts (python -m staticlms_research.characters), one per tokenizer: adds bits_per_character.',
    )
    args = parser.parse_args()
    characters = [json.loads(path.read_text()) for path in args.characters]
    export(args.root, args.paper_dir, args.name, args.runs, characters)


if __name__ == '__main__':
    main()
