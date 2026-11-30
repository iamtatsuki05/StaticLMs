"""Glue between staticlm's config and the Trainer's `report_to` integrations (W&B, TensorBoard).

Logging itself is the integrations' job. staticlm only names the run, passes the W&B settings through the
environment variables `wandb.init` reads, and adds part of the run records to both trackers under the same names.
"""

import importlib.util
import json
import os
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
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
    """`run_meta.json` items sent to the trackers only when `tracking.extra_run_meta` lists them."""

    COMMAND = 'command'
    ENVIRONMENT = 'environment'
    HOSTNAME = 'hostname'
    GIT_UNTRACKED = 'git_untracked'


def default_run_name(config_file_path: str | Path | None, now: datetime | None = None) -> str:
    """`<config name>_<YYYYmmdd-HHMMSS>_<SLURM_JOB_ID or local>`, the name used when `training.run_name` is unset."""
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


def tracking_environment(
    report_to: list[str], output_dir: str, run_name: str | None, wandb_settings: Mapping[str, str | None]
) -> dict[str, str]:
    """Environment variables to set while the trainer is built and trains.

    Args:
        report_to: Resolved `TrainingArguments.report_to`.
        output_dir: Run directory. W&B files go to `<output_dir>/wandb/` and TensorBoard events to
            `<output_dir>/runs/<run_name>/` unless `WANDB_DIR` or `TENSORBOARD_LOGGING_DIR` is already set.
        run_name: `TrainingArguments.run_name`. Without one, TensorBoard keeps the Trainer's default directory.
        wandb_settings: `WANDB_*` variable name to the value from the config, `None` when the config leaves it unset.

    Raises:
        ValueError: If the config sets W&B values but `report_to` has no `wandb`, or if the environment already
            sets one of them to a different value.
    """
    required = {name: value for name, value in wandb_settings.items() if value is not None}
    if required and 'wandb' not in report_to:
        raise ValueError(f'the config sets {", ".join(required)} through tracking.wandb_*, but report_to has no wandb')
    for name, value in required.items():
        current = os.environ.get(name)
        if current is not None and current != value:
            raise ValueError(f'the config sets {name}={value!r} but the environment has {name}={current!r}')
    defaults: dict[str, str] = {}
    if 'wandb' in report_to:
        defaults['WANDB_DIR'] = output_dir
    if 'tensorboard' in report_to and run_name is not None:
        defaults['TENSORBOARD_LOGGING_DIR'] = str(Path(output_dir) / 'runs' / run_name)
    return {name: value for name, value in defaults.items() if name not in os.environ} | required


@contextmanager
def environment_variables(values: Mapping[str, str]) -> Iterator[None]:
    """Set `values` in `os.environ` inside the block and put back what was there before, even after an error."""
    saved = {name: os.environ.get(name) for name in values}
    os.environ.update(values)
    try:
        yield
    finally:
        for name, value in saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


@contextmanager
def finish_wandb_run(report_to: list[str]) -> Iterator[None]:
    """Finish the W&B run that the block started, so the next training in this process starts its own run.

    `WandbCallback` reuses `wandb.run` when one exists, and wandb reads `WANDB_DIR`, `WANDB_RUN_GROUP`,
    `WANDB_TAGS`, ... once per process, at its first setup. Without the finish and the teardown, a second training
    would log into the first run, or start a run with the first one's settings. A run that existed before the
    block (the caller's own `wandb.init`) stays open. A run that ends with an error is finished with exit code 1.
    """
    if 'wandb' not in report_to:
        yield
        return
    import wandb

    started_before = wandb.run is not None
    exit_code = 1
    try:
        yield
        exit_code = 0
    finally:
        if not started_before and wandb.run is not None:
            wandb.finish(exit_code=exit_code)
            wandb.teardown()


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
