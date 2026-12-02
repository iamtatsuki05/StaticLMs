"""Batch-size arithmetic and DeepSpeed checks for multi-GPU training.

The parallelism itself is the Trainer's: DDP when the script is started by `torchrun` or `accelerate launch`, and
DeepSpeed ZeRO through `TrainingArguments.deepspeed`. This module only turns a global batch size into the per-device
size and rejects DeepSpeed settings that would silently change the run.
"""

import importlib.util
import os
from typing import Any

from accelerate.utils.deepspeed import HfDeepSpeedConfig

DISTRIBUTED_EXTRA = "pip install 'staticlm[distributed]'"
# Sections with which DeepSpeed builds its own optimizer or schedule in place of the Trainer's.
REPLACING_SECTIONS = ('optimizer', 'scheduler')


def load_deepspeed_config(deepspeed: str | dict[str, Any] | None) -> dict[str, Any] | None:
    """Read `TrainingArguments.deepspeed` (a JSON file path, a JSON string or a dict) the way the Trainer does."""
    if deepspeed is None:
        return None
    config: dict[str, Any] = HfDeepSpeedConfig(deepspeed).config
    return config


def autotp_size(deepspeed_config: dict[str, Any] | None) -> int:
    """Tensor-parallel degree from `tensor_parallel.autotp_size`, 1 without AutoTP."""
    if deepspeed_config is None:
        return 1
    return int(deepspeed_config.get('tensor_parallel', {}).get('autotp_size', 1))


def world_size() -> int:
    """Number of processes. `torchrun`, `accelerate launch` and the `deepspeed` launcher set `WORLD_SIZE` in every
    process; a plain `python` or `staticlm-train` run is one process."""
    return int(os.environ.get('WORLD_SIZE', '1'))


def check_deepspeed_config(deepspeed_config: dict[str, Any]) -> None:
    """Reject a DeepSpeed config that would silently override staticlm's settings, then check DeepSpeed is installed.

    Raises:
        ValueError: The config has an `optimizer` or `scheduler` section.
        ImportError: DeepSpeed is not installed.
    """
    replacing = [section for section in REPLACING_SECTIONS if section in deepspeed_config]
    if replacing:
        raise ValueError(
            f'the DeepSpeed config has {replacing}: DeepSpeed would build its own optimizer or schedule and ignore '
            'optim and lr_scheduler_type; remove the section and set these as training arguments instead'
        )
    if importlib.util.find_spec('deepspeed') is None:
        raise ImportError(f'deepspeed needs DeepSpeed: {DISTRIBUTED_EXTRA}')


def per_device_batch_size(global_batch_size: int, data_parallel: int, accumulation_steps: int) -> int:
    """`global_batch_size / (data_parallel x accumulation_steps)`, which must divide exactly."""
    windows_per_micro_batch = data_parallel * accumulation_steps
    if global_batch_size % windows_per_micro_batch:
        raise ValueError(
            f'global_batch_size ({global_batch_size}) is not divisible by data-parallel processes ({data_parallel}) '
            f'x gradient_accumulation_steps ({accumulation_steps})'
        )
    return global_batch_size // windows_per_micro_batch
