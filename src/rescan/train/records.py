"""Files that describe a training run, written next to the checkpoints in `output_dir`.

`Trainer` already saves `trainer_state.json` (with `log_history`) and `training_args.bin` in every checkpoint.
It does not record which code, environment and config produced the run, or when the run started, resumed and
saved. `RunRecordsCallback` adds those files. Only the world process zero writes them.
"""

import json
import os
import platform
import socket
import subprocess
import sys
from datetime import datetime
from enum import StrEnum
from importlib.metadata import version
from pathlib import Path
from typing import Any

import torch
import yaml
from transformers import TrainerCallback, TrainerControl, TrainerState, TrainingArguments

from rescan.train.tracking import publish_run_records

PACKAGE_DIR = Path(__file__).resolve().parents[1]
PROGRESS_FILE = 'progress.jsonl'


class MetaField(StrEnum):
    """Sections of `run_meta.json` that `records.exclude` can drop."""

    GIT = 'git'
    VERSIONS = 'versions'
    GPUS = 'gpus'
    HOSTNAME = 'hostname'
    ENVIRONMENT = 'environment'
    COMMAND = 'command'


def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec='seconds')


def _git(code_dir: Path, *args: str) -> str | None:
    try:
        result = subprocess.run(['git', *args], cwd=code_dir, capture_output=True, text=True, timeout=60, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return result.stdout if result.returncode == 0 else None


def git_state(code_dir: Path) -> tuple[dict[str, Any] | None, str]:
    """Commit and working-tree state of the repository holding `code_dir`.

    Args:
        code_dir: A directory inside the checkout that ran.

    Returns:
        `(info, patch)`. `info` is `None` when `code_dir` is not in a git checkout or git is missing. `patch` is
        `git diff HEAD --binary` (tracked changes, staged or not), empty when there are none.
    """
    commit = _git(code_dir, 'rev-parse', 'HEAD')
    status = _git(code_dir, 'status', '--porcelain')
    if commit is None or status is None:
        return None, ''
    lines = status.splitlines()
    info = {
        'commit': commit.strip(),
        'dirty': bool(lines),
        'untracked': [line[3:] for line in lines if line.startswith('??')],
    }
    return info, _git(code_dir, 'diff', 'HEAD', '--binary') or ''


def collect_run_meta(
    world_size: int, environment: list[str], exclude: list[MetaField], code_dir: Path = PACKAGE_DIR
) -> tuple[dict[str, Any], str]:
    """Describe the code, software, hardware and launch of this process.

    Args:
        world_size: Number of training processes.
        environment: Names of the environment variables to record. Unset ones are left out.
        exclude: Sections to leave out.
        code_dir: Directory whose git checkout is recorded.

    Returns:
        `(meta, patch)`: the `run_meta.json` content and the uncommitted diff (empty if none or excluded).
    """
    patch = ''
    sections: dict[MetaField, Any] = {}
    if MetaField.GIT not in exclude:
        sections[MetaField.GIT], patch = git_state(code_dir)
    if MetaField.VERSIONS not in exclude:
        sections[MetaField.VERSIONS] = {
            'python': platform.python_version(),
            'torch': torch.__version__,
            'cuda': torch.version.cuda,
            'transformers': version('transformers'),
            'rescan': version('rescan'),
        }
    if MetaField.GPUS not in exclude:
        count = torch.cuda.device_count() if torch.cuda.is_available() else 0
        sections[MetaField.GPUS] = {'count': count, 'names': [torch.cuda.get_device_name(i) for i in range(count)]}
    if MetaField.HOSTNAME not in exclude:
        sections[MetaField.HOSTNAME] = socket.gethostname()
    if MetaField.ENVIRONMENT not in exclude:
        sections[MetaField.ENVIRONMENT] = {name: os.environ[name] for name in environment if name in os.environ}
    if MetaField.COMMAND not in exclude:
        sections[MetaField.COMMAND] = sys.argv
    meta = {'time': _now(), 'world_size': world_size, **{str(k): v for k, v in sections.items()}}
    return meta, patch


def launch_index(output_dir: Path) -> int:
    """Number of earlier launches that wrote records into `output_dir` (0 for a fresh directory)."""
    if not (output_dir / 'run_meta.json').exists():
        return 0
    n = 1
    while (output_dir / f'run_meta.{n}.json').exists():
        n += 1
    return n


def record_path(output_dir: Path, stem: str, suffix: str, launch: int) -> Path:
    """`<stem><suffix>` for the first launch, `<stem>.<launch><suffix>` after it, so a resume never overwrites."""
    return output_dir / (f'{stem}{suffix}' if launch == 0 else f'{stem}.{launch}{suffix}')


def _output_dir(args: TrainingArguments) -> Path:
    assert args.output_dir is not None  # TrainingArguments fills in a default
    return Path(args.output_dir)


class RunRecordsCallback(TrainerCallback):
    """Write the resolved config, `run_meta.json` and `progress.jsonl` into `output_dir`.

    At train begin it writes `config.yaml`, `run_meta.json` and, if the checkout has uncommitted changes,
    `uncommitted.patch`. A later launch into the same directory (a resume) writes `config.1.yaml`,
    `run_meta.1.json`, ... instead. `progress.jsonl` gets one line per start, resume, checkpoint save and end.

    Args:
        config: Resolved config to save as YAML.
        environment: Environment variable names to record.
        exclude: `run_meta.json` sections to leave out.
        trackers: The trainer's callbacks. The W&B and TensorBoard integrations among them get the records too
            (`rescan.train.tracking.publish_run_records`).
    """

    def __init__(
        self,
        config: dict[str, Any],
        environment: list[str],
        exclude: list[MetaField],
        trackers: list[TrainerCallback] | None = None,
    ) -> None:
        self.config = config
        self.environment = environment
        self.exclude = exclude
        self.trackers = trackers or []
        self.launch = 0

    def _progress(self, args: TrainingArguments, state: TrainerState, event: str, **extra: Any) -> None:
        tokens = state.num_input_tokens_seen if args.include_num_input_tokens_seen != 'no' else None
        entry = {
            'event': event,
            'time': _now(),
            'step': state.global_step,
            'num_input_tokens_seen': tokens,
            'job_id': os.environ.get('SLURM_JOB_ID'),
            'world_size': args.world_size,
            'launch': self.launch,
            **extra,
        }
        with (_output_dir(args) / PROGRESS_FILE).open('a', encoding='utf-8') as f:
            f.write(json.dumps(entry) + '\n')

    def on_train_begin(
        self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs: Any
    ) -> None:
        if not state.is_world_process_zero:
            return
        output_dir = _output_dir(args)
        output_dir.mkdir(parents=True, exist_ok=True)
        self.launch = launch_index(output_dir)
        meta, patch = collect_run_meta(args.world_size, self.environment, self.exclude)
        meta = {'launch': self.launch, **meta}
        if patch:
            patch_path = record_path(output_dir, 'uncommitted', '.patch', self.launch)
            patch_path.write_text(patch, encoding='utf-8')
            meta['git']['patch'] = patch_path.name
        record_path(output_dir, 'config', '.yaml', self.launch).write_text(
            yaml.safe_dump(self.config, sort_keys=False, allow_unicode=True), encoding='utf-8'
        )
        record_path(output_dir, 'run_meta', '.json', self.launch).write_text(
            json.dumps(meta, indent=2, ensure_ascii=False) + '\n', encoding='utf-8'
        )
        publish_run_records(self.trackers, meta, self.config)
        self._progress(args, state, 'resume' if state.global_step > 0 else 'start')

    def on_save(self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs: Any) -> None:
        if state.is_world_process_zero:
            self._progress(args, state, 'save', checkpoint=f'checkpoint-{state.global_step}')

    def on_train_end(
        self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs: Any
    ) -> None:
        if state.is_world_process_zero:
            self._progress(args, state, 'end')
