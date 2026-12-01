"""Glue between staticlm's run records and the Trainer's `report_to` integrations (W&B, TensorBoard).

Logging itself is the integrations' job, configured through their own environment variables (`WANDB_PROJECT`,
`TENSORBOARD_LOGGING_DIR`, ...). staticlm only names the run and adds part of the run records to both trackers
under the same names.
"""

import importlib.util
import json
import os
from collections.abc import Mapping
from datetime import datetime
from enum import StrEnum
from pathlib import Path
from typing import Any

import yaml
from transformers import TrainerCallback
from transformers.integrations import TensorBoardCallback, WandbCallback

TRACKER_PACKAGES = {'wandb': 'wandb', 'tensorboard': 'tensorboard'}
SENT_RUN_META = ('world_size', 'versions', 'gpus')
SENT_GIT = ('commit', 'dirty')


class TrackerExtra(StrEnum):
    """`run_meta.json` items sent to the trackers only when `tracker_extra_run_meta` lists them."""

    COMMAND = 'command'
    ENVIRONMENT = 'environment'
    HOSTNAME = 'hostname'
    GIT_UNTRACKED = 'git_untracked'


def default_run_name(config_file_path: str | Path | None, now: datetime | None = None) -> str:
    """`<config name>_<YYYYmmdd-HHMMSS>_<SLURM_JOB_ID or local>`, the name used when `run_name` is unset."""
    stem = Path(config_file_path).stem if config_file_path else 'staticlm'
    now = now if now is not None else datetime.now()
    return f'{stem}_{now:%Y%m%d-%H%M%S}_{os.environ.get("SLURM_JOB_ID", "local")}'


def check_trackers_installed(report_to: list[str]) -> None:
    """Fail before training if a `report_to` integration staticlm supports is not installed."""
    for name in report_to:
        package = TRACKER_PACKAGES.get(name)
        if package is not None and importlib.util.find_spec(package) is None:
            raise ImportError(
                f'report_to includes {name!r} but {package} is not installed. '
                "Install the tracking extra: pip install 'staticlm[tracking]'"
            )


def tracker_run_meta(meta: Mapping[str, Any], extras: list[TrackerExtra]) -> dict[str, Any]:
    """The part of `run_meta.json` sent to W&B and TensorBoard.

    By default: world size, versions, GPUs and the git commit and dirty flag. `extras` adds the command, the
    recorded environment variables, the hostname or the untracked files. Sections left out of `run_meta.json`
    stay out.
    """
    sent = {name: meta[name] for name in SENT_RUN_META if name in meta}
    sent |= {extra.value: meta[extra.value] for extra in extras if extra.value in meta}
    if 'git' in meta:
        git = meta['git']
        keys = (*SENT_GIT, 'untracked') if TrackerExtra.GIT_UNTRACKED in extras else SENT_GIT
        sent['git'] = None if git is None else {key: git[key] for key in keys}
    return sent


def publish_run_records(callbacks: list[TrainerCallback], meta: dict[str, Any], config: dict[str, Any]) -> None:
    """Add `run_meta` and `staticlm_config` to the W&B run config and as TensorBoard text, once the trackers started.

    Args:
        callbacks: The trainer's callbacks. Integrations other than W&B and TensorBoard are ignored.
        meta: What to send of `run_meta.json` (`tracker_run_meta`), with secrets already masked.
        config: Resolved staticlm config with secrets already masked.
    """
    for callback in callbacks:
        if isinstance(callback, TensorBoardCallback) and callback.tb_writer is not None:
            callback.tb_writer.add_text('run_meta', f'```json\n{json.dumps(meta, indent=2)}\n```')
            callback.tb_writer.add_text('staticlm_config', f'```yaml\n{yaml.safe_dump(config, sort_keys=False)}```')
        elif isinstance(callback, WandbCallback):
            import wandb

            if wandb.run is not None:
                wandb.run.config.update({'run_meta': meta, 'staticlm_config': config}, allow_val_change=True)
