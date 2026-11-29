"""Glue between rescan's config and the Trainer's `report_to` integrations (W&B, TensorBoard).

Logging itself is the integrations' job. rescan only names the run, passes the W&B settings through the
environment variables `wandb.init` reads, and adds the run records to both trackers under the same names.
"""

import importlib.util
import json
import os
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml
from transformers import TrainerCallback
from transformers.integrations import TensorBoardCallback, WandbCallback

TRACKER_PACKAGES = {'wandb': 'wandb', 'tensorboard': 'tensorboard'}


def default_run_name(config_file_path: str | Path | None, now: datetime | None = None) -> str:
    """`<config name>_<YYYYmmdd-HHMMSS>_<SLURM_JOB_ID or local>`, the name used when `training.run_name` is unset."""
    stem = Path(config_file_path).stem if config_file_path else 'rescan'
    now = now if now is not None else datetime.now()
    return f'{stem}_{now:%Y%m%d-%H%M%S}_{os.environ.get("SLURM_JOB_ID", "local")}'


def check_trackers_installed(report_to: list[str]) -> None:
    """Fail before training if a `report_to` integration rescan supports is not installed."""
    for name in report_to:
        package = TRACKER_PACKAGES.get(name)
        if package is not None and importlib.util.find_spec(package) is None:
            raise ImportError(
                f'report_to includes {name!r} but {package} is not installed. '
                "Install the tracking extra: pip install 'rescan[tracking]'"
            )


def tracking_environment(
    report_to: list[str], output_dir: str, run_name: str | None, wandb_settings: Mapping[str, str | None]
) -> tuple[dict[str, str], dict[str, str]]:
    """Environment variables for the integrations in `report_to`.

    Args:
        report_to: Resolved `TrainingArguments.report_to`.
        output_dir: Run directory. W&B files go to `<output_dir>/wandb/` and TensorBoard events to
            `<output_dir>/runs/<run_name>/` unless `WANDB_DIR` or `TENSORBOARD_LOGGING_DIR` is already set.
        run_name: `TrainingArguments.run_name`. Without one, TensorBoard keeps the Trainer's default directory.
        wandb_settings: `WANDB_*` variable name to the value from the config, `None` when the config leaves it unset.

    Returns:
        `(required, defaults)`: variables the config sets, which must not contradict the environment, and
        variables used only when the environment does not set them.
    """
    required: dict[str, str] = {}
    defaults: dict[str, str] = {}
    if 'wandb' in report_to:
        required = {name: value for name, value in wandb_settings.items() if value is not None}
        defaults['WANDB_DIR'] = output_dir
    if 'tensorboard' in report_to and run_name is not None:
        defaults['TENSORBOARD_LOGGING_DIR'] = str(Path(output_dir) / 'runs' / run_name)
    return required, defaults


def apply_tracking_environment(required: Mapping[str, str], defaults: Mapping[str, str]) -> None:
    """Export the variables from `tracking_environment`.

    Raises:
        ValueError: If the environment already sets a required variable to a different value.
    """
    for name, value in required.items():
        current = os.environ.get(name)
        if current is not None and current != value:
            raise ValueError(f'the config sets {name}={value!r} but the environment has {name}={current!r}')
        os.environ[name] = value
    for name, value in defaults.items():
        os.environ.setdefault(name, value)


def publish_run_records(callbacks: list[TrainerCallback], meta: dict[str, Any], config: dict[str, Any]) -> None:
    """Add `run_meta` and `rescan_config` to the W&B run config and as TensorBoard text, once the trackers started.

    Args:
        callbacks: The trainer's callbacks. Integrations other than W&B and TensorBoard are ignored.
        meta: `run_meta.json` content.
        config: Resolved rescan config.
    """
    for callback in callbacks:
        if isinstance(callback, TensorBoardCallback) and callback.tb_writer is not None:
            callback.tb_writer.add_text('run_meta', f'```json\n{json.dumps(meta, indent=2)}\n```')
            callback.tb_writer.add_text('rescan_config', f'```yaml\n{yaml.safe_dump(config, sort_keys=False)}```')
        elif isinstance(callback, WandbCallback):
            import wandb

            if wandb.run is not None:
                wandb.run.config.update({'run_meta': meta, 'rescan_config': config}, allow_val_change=True)
