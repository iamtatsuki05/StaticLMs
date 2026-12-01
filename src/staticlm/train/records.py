"""Files that describe a training run, written to `<output_dir>/_staticlm/` next to the checkpoints.

`Trainer` already saves `trainer_state.json` (with `log_history`) and `training_args.bin` in every checkpoint.
It does not record which code, environment and config produced the run, or when the run started, resumed and
saved. `RunRecordsCallback` adds those files. Only the world process zero writes them. The directory name starts
with `_` because `Trainer.push_to_hub` leaves `_*` out of the upload.
"""

import json
import logging
import os
import platform
import re
import socket
import subprocess
import sys
import tomllib
from collections.abc import Callable
from datetime import datetime
from enum import StrEnum
from importlib.metadata import version
from pathlib import Path
from typing import Any

import torch
import yaml
from transformers import TrainerCallback, TrainerControl, TrainerState, TrainingArguments

from staticlm.train.tracking import TrackerExtra, publish_run_records, tracker_run_meta

logger = logging.getLogger(__name__)

PACKAGE_DIR = Path(__file__).resolve().parents[1]
RECORDS_DIR = '_staticlm'
PROGRESS_FILE = 'progress.jsonl'
DEFAULT_MAX_PATCH_BYTES = 1_000_000
SECRET_OPTION = re.compile('token|key|secret|password', re.IGNORECASE)
MASK = '<MASKED>'


class MetaField(StrEnum):
    """Sections of `run_meta.json` that `run_records_exclude` can drop."""

    GIT = 'git'
    VERSIONS = 'versions'
    GPUS = 'gpus'
    HOSTNAME = 'hostname'
    ENVIRONMENT = 'environment'
    COMMAND = 'command'


def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec='seconds')


def mask_secrets(value: Any) -> Any:
    """Replace the value of every key ending in `_token` with `<KEY>`, the rule of `TrainingArguments.to_dict`."""
    if isinstance(value, dict):
        return {
            k: f'<{k.upper()}>' if k.endswith('_token') and v is not None else mask_secrets(v)
            for k, v in value.items()
        }
    if isinstance(value, list):
        return [mask_secrets(v) for v in value]
    return value


def mask_argv(argv: list[str]) -> list[str]:
    """`argv` with the value of each option whose name contains token, key, secret or password replaced by `MASK`.

    Both `--name=value` and `--name value` are masked.
    """
    masked: list[str] = []
    hide_next = False
    for arg in argv:
        if hide_next and not arg.startswith('-'):
            masked.append(MASK)
            hide_next = False
            continue
        name, equals, _ = arg.partition('=')
        hide_next = arg.startswith('-') and SECRET_OPTION.search(name) is not None
        if hide_next and equals:
            masked.append(f'{name}={MASK}')
            hide_next = False
        else:
            masked.append(arg)
    return masked


def _git(cwd: Path, *args: str) -> bytes:
    return subprocess.run(['git', *args], cwd=cwd, capture_output=True, timeout=60, check=True).stdout


def _text(output: bytes) -> str:
    return output.decode('utf-8', errors='replace')


def staticlm_checkout(package_dir: Path) -> Path | None:
    """Top level of the git checkout holding `package_dir`, if that checkout is staticlm's own repository.

    A wheel installed into another project's virtualenv, or under a home directory kept in git, sits inside a
    repository that has nothing to do with staticlm. Recording that repository's commit and diff would be wrong.

    Raises:
        OSError, subprocess.SubprocessError: If `package_dir` is in staticlm's checkout but git cannot read it
            (git missing, an unsafe directory, a timeout).
    """
    package_dir = package_dir.resolve()
    top = package_dir.parents[1]
    if package_dir.parent.name != 'src' or not (top / '.git').exists():
        return None
    try:
        name = tomllib.loads((top / 'pyproject.toml').read_text(encoding='utf-8'))['project']['name']
    except (OSError, ValueError, KeyError, TypeError):
        return None
    if name != 'staticlm':
        return None
    toplevel = Path(_text(_git(top, 'rev-parse', '--show-toplevel')).strip())
    return top if toplevel.resolve() == top else None


def git_state(package_dir: Path) -> tuple[dict[str, Any] | None, bytes]:
    """Commit and working-tree state of the staticlm checkout holding `package_dir`.

    Args:
        package_dir: Directory of the imported `staticlm` package.

    Returns:
        `(info, patch)`. `info` is `None` when `package_dir` is not in a git checkout of staticlm or git is missing.
        `patch` is `git diff HEAD --binary` (tracked changes, staged or not) as raw bytes, empty when there are none.
    """
    top = staticlm_checkout(package_dir)
    if top is None:
        return None, b''
    lines = _text(_git(top, 'status', '--porcelain')).splitlines()
    info = {
        'commit': _text(_git(top, 'rev-parse', 'HEAD')).strip(),
        'dirty': bool(lines),
        'untracked': [line[3:] for line in lines if line.startswith('??')],
    }
    return info, _git(top, 'diff', 'HEAD', '--binary')


def _gpus() -> dict[str, Any]:
    count = torch.cuda.device_count() if torch.cuda.is_available() else 0
    return {'count': count, 'names': [torch.cuda.get_device_name(i) for i in range(count)]}


def collect_run_meta(
    world_size: int,
    environment: list[str],
    exclude: list[MetaField],
    max_patch_bytes: int = DEFAULT_MAX_PATCH_BYTES,
    package_dir: Path = PACKAGE_DIR,
) -> tuple[dict[str, Any], bytes]:
    """Describe the code, software, hardware and launch of this process.

    A section that cannot be collected is recorded as `None` and named in one warning, so a records problem never
    stops training.

    Args:
        world_size: Number of training processes.
        environment: Names of the environment variables to record. Unset ones are left out.
        exclude: Sections to leave out.
        max_patch_bytes: Longest uncommitted diff to keep. A longer one is cut, and `git.patch_truncated` says so.
        package_dir: Directory of the `staticlm` package whose checkout is recorded.

    Returns:
        `(meta, patch)`: the `run_meta.json` content and the uncommitted diff (empty if none or excluded).
    """
    patch = b''

    def git() -> dict[str, Any] | None:
        nonlocal patch
        info, full = git_state(package_dir)
        if info is not None and full:
            info['patch_bytes'] = len(full)
            info['patch_truncated'] = len(full) > max_patch_bytes
            patch = full[:max_patch_bytes]
        return info

    collectors: dict[MetaField, Callable[[], Any]] = {
        MetaField.GIT: git,
        MetaField.VERSIONS: lambda: {
            'python': platform.python_version(),
            'torch': torch.__version__,
            'cuda': torch.version.cuda,
            'transformers': version('transformers'),
            'staticlm': version('staticlm'),
        },
        MetaField.GPUS: _gpus,
        MetaField.HOSTNAME: socket.gethostname,
        MetaField.ENVIRONMENT: lambda: {name: os.environ[name] for name in environment if name in os.environ},
        MetaField.COMMAND: lambda: mask_argv(sys.argv),
    }
    sections: dict[str, Any] = {}
    failures: list[str] = []
    for field, collect in collectors.items():
        if field in exclude:
            continue
        try:
            sections[field.value] = collect()
        except (OSError, subprocess.SubprocessError, ImportError, RuntimeError, ValueError) as error:
            sections[field.value] = None
            failures.append(f'{field.value} ({type(error).__name__}: {error})')
    if failures:
        logger.warning(f'Run records could not collect {", ".join(failures)}; recorded as null')
    return {'time': _now(), 'world_size': world_size, **sections}, patch


def launch_index(records_dir: Path) -> int:
    """Number of earlier launches that wrote records into `records_dir` (0 for a fresh directory)."""
    if not (records_dir / 'run_meta.json').exists():
        return 0
    n = 1
    while (records_dir / f'run_meta.{n}.json').exists():
        n += 1
    return n


def record_path(records_dir: Path, stem: str, suffix: str, launch: int) -> Path:
    """`<stem><suffix>` for the first launch, `<stem>.<launch><suffix>` after it, so a resume never overwrites."""
    return records_dir / (f'{stem}{suffix}' if launch == 0 else f'{stem}.{launch}{suffix}')


def _records_dir(args: TrainingArguments) -> Path:
    assert args.output_dir is not None  # TrainingArguments fills in a default
    return Path(args.output_dir) / RECORDS_DIR


class RunRecordsCallback(TrainerCallback):
    """Write the arguments as given, `run_meta.json` and `progress.jsonl` into `<output_dir>/_staticlm/`.

    At train begin it writes `config.yaml`, `run_meta.json` and, if the checkout has uncommitted changes,
    `uncommitted.patch`. A later launch into the same directory (a resume) writes `config.1.yaml`,
    `run_meta.1.json`, ... instead. `progress.jsonl` gets one line per start, resume, checkpoint save and end.

    Args:
        config: The arguments as given (config file and flags, see `parse_arguments`), saved as a flat YAML file
            that `staticlm-train` reads back. Values of keys ending in `_token` are masked.
        environment: Environment variable names to record.
        exclude: `run_meta.json` sections to leave out.
        max_patch_bytes: Longest `uncommitted.patch` to write.
        trackers: The trainer's callbacks. The W&B and TensorBoard integrations among them get the masked config
            and part of `run_meta.json` (`staticlm.train.tracking.tracker_run_meta`).
        tracker_extras: `run_meta.json` items to send to the trackers on top of the default.
    """

    def __init__(
        self,
        config: dict[str, Any],
        environment: list[str],
        exclude: list[MetaField],
        max_patch_bytes: int = DEFAULT_MAX_PATCH_BYTES,
        trackers: list[TrainerCallback] | None = None,
        tracker_extras: list[TrackerExtra] | None = None,
    ) -> None:
        # argparse hands some flags over as str enums (`--debug`), which yaml.safe_dump refuses; JSON writes their value.
        self.config = mask_secrets(json.loads(json.dumps(config)))
        self.environment = environment
        self.exclude = exclude
        self.max_patch_bytes = max_patch_bytes
        self.trackers = trackers or []
        self.tracker_extras = tracker_extras or []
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
        with (_records_dir(args) / PROGRESS_FILE).open('a', encoding='utf-8') as f:
            f.write(json.dumps(entry) + '\n')

    def on_train_begin(
        self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs: Any
    ) -> None:
        if not state.is_world_process_zero:
            return
        records_dir = _records_dir(args)
        records_dir.mkdir(parents=True, exist_ok=True)
        self.launch = launch_index(records_dir)
        meta, patch = collect_run_meta(args.world_size, self.environment, self.exclude, self.max_patch_bytes)
        meta = {'launch': self.launch, **meta}
        if patch:
            patch_path = record_path(records_dir, 'uncommitted', '.patch', self.launch)
            patch_path.write_bytes(patch)
            meta['git']['patch'] = patch_path.name
        record_path(records_dir, 'config', '.yaml', self.launch).write_text(
            yaml.safe_dump(self.config, sort_keys=False, allow_unicode=True), encoding='utf-8'
        )
        record_path(records_dir, 'run_meta', '.json', self.launch).write_text(
            json.dumps(meta, indent=2, ensure_ascii=False) + '\n', encoding='utf-8'
        )
        publish_run_records(self.trackers, tracker_run_meta(meta, self.tracker_extras), self.config)
        self._progress(args, state, 'resume' if state.global_step > 0 else 'start')

    def on_save(self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs: Any) -> None:
        if state.is_world_process_zero:
            self._progress(args, state, 'save', checkpoint=f'checkpoint-{state.global_step}')

    def on_train_end(
        self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs: Any
    ) -> None:
        if state.is_world_process_zero:
            self._progress(args, state, 'end')
