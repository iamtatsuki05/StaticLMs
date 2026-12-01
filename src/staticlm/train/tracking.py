"""Checks for the Trainer's `report_to` integrations (W&B, TensorBoard), and the run name staticlm gives them.

Logging itself is the integrations' job, configured through their own environment variables (`WANDB_PROJECT`,
`TENSORBOARD_LOGGING_DIR`, ...).
"""

import importlib.util
import os
from datetime import datetime
from pathlib import Path

TRACKER_PACKAGES = {'wandb': 'wandb', 'tensorboard': 'tensorboard'}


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
