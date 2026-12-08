"""Grids of training runs and a launcher that keeps a number of them queued on Slurm.

A grid file (YAML) names the axes of a sweep; each axis maps a label to the flags it adds. The product of the axes
gives one run per combination, named `<name>_<label>_<label>...`, so a run keeps its name when the grid grows.
`rules` adjust the runs a `when` clause matches: more `flags`, more `sbatch` options, a later `tier`, or `skip`.

    name: p0
    group: p1-pilot                 # W&B group
    entry: research                 # staticlms or research, as the run root's runner takes it
    evals: '512'
    train_config: code/examples/config/train/lm_baseline_fineweb.yaml
    flags: --max_steps 300 ...      # every run's flags
    axes:
      size: {S0: --text_config_overrides n_layer=2,n_embd=128,n_head=2, ...}
      gpu: {a100: '', a6000: ''}
    rules:
      - when: {gpu: [a100]}
        sbatch: --gres=gpu:a100:1
      - when: {size: [S7]}
        tier: 1                     # submitted only when no run of a lower tier waits to be submitted

`python -m staticlms_research.sweep launch GRID --root ROOT --job_prefix slm-v10-w3 --max_jobs 4 --script RUNNER`
writes one runs file per run (`ROOT/runs/<grid name>/<run>.txt`, the line format of the root's runner) and submits
the runs that are neither done nor queued, in tier and file order, until `max_jobs` jobs with the prefix are queued.
It is idempotent: a done run (`outputs/<run>/<done_file>`) is skipped, a queued one is left alone, a failed one is
submitted again until it has failed `max_attempts` times, and one that its time limit stopped is submitted again
until it is done. Run it again at any time, for example at the end of each
job, to keep the queue full.
"""

import argparse
import fcntl
import itertools
import re
import shlex
import subprocess
from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import yaml

from staticlms_research.train import INCOMPLETE

LABEL = re.compile(r'[A-Za-z0-9.-]+')


@dataclass(frozen=True)
class Run:
    name: str
    group: str
    entry: str
    evals: str
    train_config: str
    flags: str
    sbatch: str = ''
    tier: int = 0

    def line(self) -> str:
        """The run as one line of a runs file: `name|wandb group|entry|eval block sizes|train config file|flags`."""
        return f'{self.name}|{self.group}|{self.entry}|{self.evals}|{self.train_config}|{self.flags}'


def _join(*parts: str) -> str:
    return ' '.join(part.strip() for part in parts if part and part.strip())


def expand(grid: dict[str, Any]) -> list[Run]:
    """The runs of `grid`, in the order of its axes' product, without the skipped ones.

    Raises:
        ValueError: A label is not made of letters, digits, `.` and `-`; a rule names an unknown axis or label; a
            field holds `|` or a line break; two runs get one name.
    """
    axes: dict[str, dict[str, str]] = {axis: dict(labels) for axis, labels in grid['axes'].items()}
    for axis, labels in axes.items():
        for label in labels:
            if not LABEL.fullmatch(str(label)):
                raise ValueError(f'label {label!r} of axis {axis!r} must match {LABEL.pattern}')
    rules = grid.get('rules', [])
    for rule in rules:
        for axis, labels in rule['when'].items():
            if axis not in axes or not set(map(str, labels)) <= set(map(str, axes[axis])):
                raise ValueError(f'rule {rule} names an axis or label the grid does not have')
    base = Run(
        name='',
        group=grid['group'],
        entry=grid['entry'],
        evals=str(grid['evals']),
        train_config=grid['train_config'],
        flags=_join(grid.get('flags', '')),
    )
    runs = []
    for combination in itertools.product(*(labels.items() for labels in axes.values())):
        chosen = {axis: str(label) for axis, (label, _) in zip(axes, combination, strict=True)}
        run = replace(
            base,
            name='_'.join([grid['name'], *chosen.values()]),
            flags=_join(base.flags, *(flags or '' for _, flags in combination)),
        )
        skip = False
        for rule in rules:
            if all(chosen[axis] in map(str, labels) for axis, labels in rule['when'].items()):
                skip = skip or rule.get('skip', False)
                run = replace(
                    run,
                    flags=_join(run.flags, rule.get('flags', '')),
                    sbatch=_join(run.sbatch, rule.get('sbatch', '')),
                    tier=max(run.tier, rule.get('tier', 0)),
                )
        if not skip:
            runs.append(run)
    for run in runs:
        fields = (run.name, run.group, run.entry, run.evals, run.train_config, run.flags, run.sbatch)
        if any(bad in field for field in fields for bad in '|\n'):
            raise ValueError(f'run {run.name} has a | or a line break in a field')
    names = [run.name for run in runs]
    if len(set(names)) != len(names):
        raise ValueError('two runs of the grid have the same name')
    return runs


def load_grid(path: Path) -> tuple[str, list[Run]]:
    grid = yaml.safe_load(path.read_text())
    return grid['name'], expand(grid)


@dataclass(frozen=True)
class RunState:
    done: bool
    queued: bool
    failures: int
    stalled: bool = False


def progress(out: Path) -> str:
    """What a job of a run can advance: `trained` once the run has its `eval.json`; before that the step of the run's
    last complete checkpoint, which every save writes to `incomplete`; empty for none (no run yet, or no checkpoint
    yet: `started`)."""
    if (out / 'eval.json').exists():
        return 'trained'
    marker = out / INCOMPLETE
    text = marker.read_text().strip() if marker.exists() else ''
    return text if text.isdigit() else ''


def advanced(before: str, now: str) -> bool:
    if now == 'trained':
        return before != 'trained'
    return now.isdigit() and (not before.isdigit() or int(now) > int(before))


def run_state(outputs: Path, name: str, done_file: str, queued: bool) -> RunState:
    """The state of a run from its files.

    A run the launcher has submitted (`<run>.launches`, one line per submission: the progress then) failed once for
    every `<run>.stalled-<submission>` mark of the submissions since the last one that advanced; it is `stalled`, a
    failure not yet marked, when no job is queued and its last
    submission advanced nothing: it neither finished training nor stopped at its time limit at a later step. That
    covers a crash, a job the scheduler killed and a failed final evaluation alike, so a run is retried at most
    `max_attempts` times without progress. A run submitted before these records counts the attempts the runner moved
    aside (`<run>.failed-*`) and an unfinished output directory that does not resume."""
    out = outputs / name
    done = (out / done_file).exists()
    launches = outputs / f'{name}.launches'
    if launches.exists():
        lines = launches.read_text().splitlines()
        # Failures since the last submission that advanced: a long chain of chunks does not add up its rare
        # failures, while a run that stops advancing is given up after max_attempts.
        failures = 0
        while (outputs / f'{name}.stalled-{len(lines) - failures}').exists():
            failures += 1
        marked = (outputs / f'{name}.stalled-{len(lines)}').exists()  # this submission's failure, already counted
        # Against the furthest any submission had got: a crash that lost its checkpoint and then reaches a step
        # already reached once has not advanced the run.
        furthest = max(lines, key=lambda line: (line == 'trained', int(line) if line.isdigit() else -1), default='')
        stalled = not done and not queued and not marked and not advanced(furthest, progress(out))
        return RunState(done=done, queued=queued, failures=failures, stalled=stalled)
    failures = len(list(outputs.glob(f'{name}.failed-*')))
    if out.exists() and not done and not queued and not progress(out).isdigit():
        failures += 1
    return RunState(done=done, queued=queued, failures=failures)


def to_submit(
    runs: list[Run], states: dict[str, RunState], free_slots: int, max_attempts: int
) -> tuple[list[Run], list[Run]]:
    """The runs to submit now, in tier and grid order, and the runs given up after `max_attempts` failures.

    A run of a tier waits while a run of a lower tier waits to be submitted (neither done, queued nor given up):
    a later tier only takes the slots the lower tiers leave free.
    """
    given_up = [run for run in runs if not states[run.name].done and states[run.name].failures >= max_attempts]
    chosen: list[Run] = []
    for tier in sorted({run.tier for run in runs}):
        if free_slots - len(chosen) <= 0:
            break
        lower = [run for run in runs if run.tier < tier]
        waiting = [run for run in lower if not states[run.name].done and not states[run.name].queued]
        if any(run not in given_up and run not in chosen for run in waiting):
            break
        for run in runs:
            if run.tier != tier or len(chosen) >= free_slots:
                continue
            state = states[run.name]
            if not state.done and not state.queued and run not in given_up:
                chosen.append(run)
    return chosen, given_up


def queued_job_names() -> list[str]:
    """Names of this user's jobs in the queue (pending or running), one per task of a job array."""
    result = subprocess.run(
        ['squeue', '--me', '--array', '--noheader', '--format=%j'], capture_output=True, text=True, check=True
    )
    return [line.strip() for line in result.stdout.splitlines() if line.strip()]


def launch(
    grid_path: Path,
    root: Path,
    job_prefix: str,
    max_jobs: int,
    script: str,
    sbatch_args: str,
    done_file: str = 'eval.json',
    max_attempts: int = 2,
    dry_run: bool = False,
    ignore_job: str | None = None,
    share: int | None = None,
    others: tuple[str, ...] = (),
    min_jobs: int = 2,
    queued: Callable[[], list[str]] = queued_job_names,
    submit: Callable[[list[str]], str] | None = None,
) -> list[str]:
    """Submit what the queue has room for; returns the names of the runs submitted (or that would be).

    `ignore_job` is a job name not to count as queued: the job that runs the launcher as it ends. With `share`, the
    cap is what the jobs of `others` (name prefixes of other workers' jobs, each task of an array counted) leave of a
    share of the GPUs, between `min_jobs` and `max_jobs`.
    """
    name, runs = load_grid(grid_path)
    runs_dir = root / 'runs' / name
    runs_dir.mkdir(parents=True, exist_ok=True)
    with open(root / 'runs' / '.launch.lock', 'w') as lock:
        # Two jobs that end together both run the launcher; one at a time, so that a run is submitted once.
        fcntl.flock(lock, fcntl.LOCK_EX)
        jobs = queued()
        if ignore_job in jobs:
            jobs.remove(ignore_job)
        mine = [job for job in jobs if job.startswith(f'{job_prefix}-')]
        cap = max_jobs
        if share is not None:
            theirs = sum(job.startswith(others) for job in jobs) if others else 0
            cap = max(min_jobs, min(max_jobs, share - theirs))
        outputs = root / 'outputs'
        outputs.mkdir(exist_ok=True)

        def states_now() -> dict[str, RunState]:
            return {
                run.name: run_state(outputs, run.name, done_file, f'{job_prefix}-{run.name}' in jobs) for run in runs
            }

        states = states_now()
        for run_name, state in states.items():
            if state.stalled and not dry_run:
                submissions = len((outputs / f'{run_name}.launches').read_text().splitlines())
                (outputs / f'{run_name}.stalled-{submissions}').touch()
                print(f'no progress since its last submission: {run_name} (failure {state.failures + 1})')
        states = states_now() if any(state.stalled for state in states.values()) and not dry_run else states
        chosen, given_up = to_submit(runs, states, cap - len(mine), max_attempts)
        for run in given_up:
            print(f'given up after {states[run.name].failures} failures: {run.name}')
        done = sum(state.done for state in states.values())
        print(f'{name}: {len(runs)} runs, {done} done, {len(mine)} of {cap} jobs queued, submitting {len(chosen)}')
        for run in chosen:
            runs_file = runs_dir / f'{run.name}.txt'
            command = [
                'sbatch',
                '--parsable',
                f'--job-name={job_prefix}-{run.name}',
                f'--export=ALL,W={root},RUNS={runs_file}',
                *shlex.split(sbatch_args),
                *shlex.split(run.sbatch),
                script,
            ]
            if dry_run:
                print(' '.join(map(shlex.quote, command)))
                continue
            runs_file.write_text(run.line() + '\n')
            job_id = (submit or _sbatch)(command)
            with (outputs / f'{run.name}.launches').open('a') as launches:
                launches.write(progress(outputs / run.name) + '\n')
            print(f'submitted {run.name}: job {job_id}')
    return [run.name for run in chosen]


def _sbatch(command: list[str]) -> str:
    job_id = subprocess.run(command, capture_output=True, text=True, check=True).stdout.strip()
    readback = subprocess.run(['scontrol', 'show', 'job', '-o', job_id], capture_output=True, text=True, check=True)
    fields = dict(item.split('=', 1) for item in readback.stdout.split() if '=' in item)
    print(' '.join(f'{key}={fields.get(key)}' for key in ('JobId', 'JobName', 'Partition', 'TresPerNode', 'MailType')))
    return job_id


def _lines(runs: list[Run]) -> Iterator[str]:
    for run in runs:
        yield f'{run.tier}\t{run.sbatch}\t{run.line()}'


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description='Expand a grid of runs, or submit what the queue has room for.')
    commands = parser.add_subparsers(dest='command', required=True)
    show = commands.add_parser('expand', help='Print tier, sbatch options and runs line of each run.')
    show.add_argument('grid', type=Path)
    go = commands.add_parser('launch', help='Submit the runs that are neither done nor queued.')
    go.add_argument('grid', type=Path)
    go.add_argument('--root', type=Path, required=True, help='Run root: outputs/ and runs/ are under it.')
    go.add_argument('--job_prefix', required=True, help='Job names are <prefix>-<run>; the cap counts these.')
    go.add_argument('--max_jobs', type=int, required=True)
    go.add_argument('--share', type=int, help='GPUs shared with other workers; the cap is what their jobs leave.')
    go.add_argument('--others', nargs='+', default=[], help="Name prefixes of the other workers' jobs.")
    go.add_argument('--min_jobs', type=int, default=2, help='The cap never goes below this with --share.')
    go.add_argument('--script', required=True, help='The runner sbatch script; it reads W and RUNS.')
    go.add_argument('--sbatch_args', default='', help='Options for every sbatch (partition, time, mail ...).')
    go.add_argument('--done_file', default='eval.json')
    go.add_argument('--max_attempts', type=int, default=2)
    go.add_argument('--dry_run', action='store_true')
    go.add_argument('--ignore_job', help='A job name not to count as queued (the ending job that runs the launcher).')
    args = parser.parse_args(argv)
    if args.command == 'expand':
        _, runs = load_grid(args.grid)
        print('\n'.join(_lines(runs)))
        return
    launch(
        args.grid,
        args.root.resolve(),
        args.job_prefix,
        args.max_jobs,
        args.script,
        args.sbatch_args,
        args.done_file,
        args.max_attempts,
        args.dry_run,
        args.ignore_job,
        args.share,
        tuple(args.others),
        args.min_jobs,
    )


if __name__ == '__main__':
    main()
