"""Batch-size arithmetic and DeepSpeed checks for multi-GPU training.

The parallelism itself is the Trainer's: DDP when the script is started by `torchrun` or `accelerate launch`, and
DeepSpeed ZeRO or AutoTP tensor parallelism through `TrainingArguments.deepspeed`. This module only turns a
global batch size into the per-device size and rejects DeepSpeed settings that would silently change the run.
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
        ValueError: The config has an `optimizer` or `scheduler` section, or an AutoTP setting the Trainer cannot
            run as written.
        ImportError: DeepSpeed is not installed.
    """
    replacing = [section for section in REPLACING_SECTIONS if section in deepspeed_config]
    if replacing:
        raise ValueError(
            f'the DeepSpeed config has {replacing}: DeepSpeed would build its own optimizer or schedule and ignore '
            'training.optim, lr_scheduler_type, custom_lr_scheduler and decay_all_parameters; remove the section and '
            'set these under training instead'
        )
    tensor_parallel = autotp_size(deepspeed_config)
    if tensor_parallel < 1:
        # DeepSpeed reads 0 as off, but the Trainer divides the world size by it.
        raise ValueError(f'tensor_parallel.autotp_size must be at least 1, got {tensor_parallel}')
    if tensor_parallel > 1:
        # accelerate builds one tensor-parallel group of all processes and gives every process the same batch.
        if world_size() != tensor_parallel:
            raise ValueError(
                f'tensor_parallel.autotp_size ({tensor_parallel}) must equal the number of processes '
                f'({world_size()}): the Trainer puts every process in one tensor-parallel group, so the processes '
                'beyond autotp_size would repeat the same batch'
            )
        zero = deepspeed_config.get('zero_optimization', {})
        if zero.get('stage3_gather_16bit_weights_on_model_save') is not True:
            raise ValueError(
                'AutoTP needs zero_optimization.stage3_gather_16bit_weights_on_model_save: true; without it the '
                'Trainer cannot gather the tensor-parallel shards and saves no model weights'
            )
    if importlib.util.find_spec('deepspeed') is None:
        raise ImportError(f'training.deepspeed needs DeepSpeed: {DISTRIBUTED_EXTRA}')


def data_parallel_size(deepspeed_config: dict[str, Any] | None) -> int:
    """Number of processes that read different batches: every process, except that AutoTP ranks share one batch.

    `check_deepspeed_config` makes AutoTP span all processes, so under AutoTP this is 1.
    """
    return world_size() // autotp_size(deepspeed_config)


def per_device_batch_size(global_batch_size: int, data_parallel: int, accumulation_steps: int) -> int:
    """`global_batch_size / (data_parallel x accumulation_steps)`, which must divide exactly."""
    windows_per_micro_batch = data_parallel * accumulation_steps
    if global_batch_size % windows_per_micro_batch:
        raise ValueError(
            f'global_batch_size ({global_batch_size}) is not divisible by data-parallel processes ({data_parallel}) '
            f'x gradient_accumulation_steps ({accumulation_steps})'
        )
    return global_batch_size // windows_per_micro_batch
