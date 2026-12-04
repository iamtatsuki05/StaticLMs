"""`StaticLMTrainingArguments`: transformers' `TrainingArguments` with StaticLM's batch and optimizer options, and
the batch-size arithmetic and DeepSpeed checks for multi-GPU training.

The parallelism itself is the Trainer's: DDP when the script is started by `torchrun` or `accelerate launch`, and
DeepSpeed ZeRO through `TrainingArguments.deepspeed`. This module only turns a global batch size into the per-device
size and rejects DeepSpeed settings that would silently change the run.
"""

import math
import os
from dataclasses import dataclass, field
from typing import Any, ClassVar

from accelerate.utils.deepspeed import HfDeepSpeedConfig
from transformers import SchedulerType, TrainingArguments
from transformers.integrations.deepspeed import is_deepspeed_available
from transformers.trainer_pt_utils import AcceleratorConfig
from transformers.training_args import OptimizerNames
from transformers.utils import is_accelerate_available, strtobool

DISTRIBUTED_EXTRA = "pip install 'staticlm[distributed]'"
# Sections with which DeepSpeed builds its own optimizer or schedule in place of the Trainer's.
REPLACING_SECTIONS = ('optimizer', 'scheduler')
ACCELERATE_FOR_TENSOR_PARALLEL = '1.12.0'
"""The first accelerate whose Trainer integration takes a model that transformers split for tensor parallelism."""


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
    process; a plain `python` or `staticlm train` run is one process."""
    return int(os.environ.get('WORLD_SIZE', '1'))


def check_deepspeed_config(deepspeed_config: dict[str, Any]) -> None:
    """Reject a DeepSpeed config that would silently override StaticLM's settings, then check DeepSpeed is installed.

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
    if not is_deepspeed_available():
        raise ImportError(f'deepspeed needs DeepSpeed: {DISTRIBUTED_EXTRA}')


def per_device_batch_size(global_batch_size: int, data_parallel: int, accumulation_steps: int) -> int:
    """`global_batch_size / (data_parallel x accumulation_steps)`, which must divide exactly."""
    divisor = data_parallel * accumulation_steps
    if global_batch_size % divisor:
        raise ValueError(
            f'global_batch_size ({global_batch_size}) is not divisible by data-parallel processes ({data_parallel}) '
            f'x gradient_accumulation_steps ({accumulation_steps})'
        )
    return global_batch_size // divisor


WSD_DEFAULTS: dict[str, Any] = {'num_decay_steps': 0.3, 'decay_type': 'linear'}
"""What `warmup_stable_decay` uses for the `lr_scheduler_kwargs` that leave these out: a straight-line decay to
`min_lr_ratio` (transformers' default 0) over the last 30% of the steps. transformers would decay with a cosine and
needs `num_decay_steps`."""


def wsd_kwargs(lr_scheduler_kwargs: dict[str, Any], num_training_steps: int) -> dict[str, Any]:
    """`lr_scheduler_kwargs` of `warmup_stable_decay` over `num_training_steps` steps, completed with `WSD_DEFAULTS`
    and with a `num_decay_steps` below 1 read as a share of the steps."""
    kwargs = lr_scheduler_kwargs | {
        key: value for key, value in WSD_DEFAULTS.items() if key not in lr_scheduler_kwargs
    }
    if isinstance(kwargs['num_decay_steps'], float):
        kwargs['num_decay_steps'] = round(kwargs['num_decay_steps'] * num_training_steps)
    return kwargs


MUON_COMPANION_OPTIMIZERS = frozenset({'adamw_torch', 'adamw_torch_fused', 'adafactor', 'sgd'})
"""Values of `optim` that `use_muon` can pair with Muon, and that `learning_rate_multipliers` can split into groups."""


@dataclass
class StaticLMTrainingArguments(TrainingArguments):
    """`TrainingArguments` with StaticLM's batch and optimizer options.

    `use_muon` trains the weight matrices with Muon (`muon_learning_rate`, `muon_momentum`) and the rest with `optim`.
    `logging_nan_inf_filter` defaults to false, so that no step waits for the GPU to check its loss.

    Args:
        lr_scheduler_type (`str` or `SchedulerType`, *optional*, defaults to `'warmup_stable_decay'`):
            The Trainer's option, WSD by default in staticlm (`linear` in the Trainer); any transformers schedule
            (`cosine`, `cosine_with_min_lr`, `linear`, ...) can be chosen. Without them in `lr_scheduler_kwargs`, WSD
            decays linearly (`decay_type: linear`) over the last 30% of the steps (`num_decay_steps: 0.3`). Its
            `num_decay_steps` is a number of steps, or, as a float below 1, a share of the training steps.
        logging_nan_inf_filter (`bool`, *optional*, defaults to `False`):
            The Trainer's option, false by default in StaticLM (true in the Trainer). When true, every step checks its
            loss for NaN or inf, which makes the CPU wait for the GPU, logs such a loss as the average of the others,
            and leaves NaN or inf blocks out of `eval_loss`. When false, a NaN or inf training loss stops training at
            the next log.
        global_batch_size (`int`, *optional*):
            Blocks per optimizer step over all processes. Sets `per_device_train_batch_size` to
            `global_batch_size / (data-parallel processes x gradient_accumulation_steps)`; leave
            `per_device_train_batch_size` at its default when you set this.
        use_muon (`bool`, *optional*, defaults to `False`):
            Update the `nn.Linear` and GPT-2 `Conv1D` weight matrices (all but the vocabulary projection) with
            `torch.optim.Muon` and every other parameter with `optim`.
        muon_learning_rate (`float`, *optional*, defaults to `1e-3`):
            Peak learning rate of Muon (`lr` of `torch.optim.Muon`, whose default it takes); the schedule scales it like
            `learning_rate`.
        muon_momentum (`float`, *optional*, defaults to `0.95`):
            Momentum of Muon.
        learning_rate_multipliers (`dict[str, float]`, *optional*):
            Train the parameters of each named component of the model (`input`, `body`, `output`; `classifier` in
            place of `output` for sequence classification; kinds of the body's layers such as lfm2's `body.conv`)
            at `learning_rate` times its multiplier, and under `use_muon` its matrices at `muon_learning_rate` times
            it. The most specific name wins; the schedule scales every rate alike. A parameter no name covers keeps
            the rate; an unknown name is an error.

    The other arguments are those of `transformers.TrainingArguments`.
    """

    _argument_group_name: ClassVar[str] = 'training'

    lr_scheduler_type: SchedulerType | str = field(
        default='warmup_stable_decay',
        metadata={
            'help': "The Trainer's option, WSD by default in staticlm (linear in the Trainer); any transformers "
            'schedule (cosine, cosine_with_min_lr, linear, ...) can be chosen. Without them in lr_scheduler_kwargs, '
            'WSD decays linearly (decay_type: linear) over the last 30%% of the steps (num_decay_steps: 0.3). Its '
            'num_decay_steps is a number of steps, or, as a float below 1, a share of the training steps.'
        },
    )

    global_batch_size: int | None = field(
        default=None,
        metadata={
            'help': 'Blocks per optimizer step over all processes. Sets per_device_train_batch_size to '
            'global_batch_size / (data-parallel processes x gradient_accumulation_steps); leave '
            'per_device_train_batch_size at its default when you set this.'
        },
    )
    logging_nan_inf_filter: bool = field(
        default=False,
        metadata={
            'help': "The Trainer's option, false by default in StaticLM (true in the Trainer). When true, every step "
            'checks its loss for NaN or inf, which makes the CPU wait for the GPU, logs such a loss as the average '
            'of the others, and leaves NaN or inf blocks out of eval_loss. When false, a NaN or inf training loss '
            'stops training at the next log.'
        },
    )

    use_muon: bool = field(
        default=False,
        metadata={
            'help': 'Update the nn.Linear and GPT-2 Conv1D weight matrices (all but the vocabulary projection) with '
            'torch.optim.Muon and every other parameter with `optim`.'
        },
    )
    muon_learning_rate: float = field(
        default=1e-3,
        metadata={
            'help': "Peak learning rate of Muon (torch.optim.Muon's lr, whose default it takes); the schedule scales it "
            'like learning_rate.'
        },
    )
    muon_momentum: float = field(default=0.95, metadata={'help': 'Momentum of Muon.'})
    learning_rate_multipliers: dict[str, float] | str | None = field(
        default=None,
        metadata={
            'help': 'Train the parameters of each named component of the model (input, body, output; classifier in '
            "place of output for sequence classification; kinds of the body's layers such as lfm2's body.conv) at "
            'learning_rate times its multiplier, and under use_muon its matrices at muon_learning_rate times it, for '
            'example {"input": 3}. The most specific name wins; the schedule scales every rate alike. A parameter no '
            'name covers keeps the rate; an unknown name is an error.'
        },
    )

    # transformers reads a JSON object given for these as a string (a flag) into a dict.
    _VALID_DICT_FIELDS = TrainingArguments._VALID_DICT_FIELDS + ['learning_rate_multipliers']

    def __post_init__(self) -> None:
        if self.use_muon and self.deepspeed is not None:
            raise ValueError('use_muon cannot be combined with deepspeed, which wraps a single optimizer')
        if self.use_muon and self.muon_learning_rate <= 0:
            raise ValueError(f'muon_learning_rate must be positive, got {self.muon_learning_rate}')
        if self.use_muon and not 0 <= self.muon_momentum < 1:
            raise ValueError(f'muon_momentum must be in [0, 1), got {self.muon_momentum}')
        if self.deepspeed is None and strtobool(os.environ.get('ACCELERATE_USE_DEEPSPEED', 'false')):
            raise ValueError(
                'DeepSpeed was chosen through accelerate (accelerate config or --use_deepspeed), which bypasses '
                "StaticLM's checks; pass the DeepSpeed config with the deepspeed argument instead"
            )
        if self.deepspeed is not None:
            deepspeed_config = load_deepspeed_config(self.deepspeed)
            assert deepspeed_config is not None
            self.tensor_parallel_size()
            check_deepspeed_config(deepspeed_config)
        self._check_tensor_parallel()
        if self.global_batch_size is not None:
            self._set_per_device_batch_size(self.global_batch_size)
        super().__post_init__()
        if self.lr_scheduler_type == SchedulerType.WARMUP_STABLE_DECAY and isinstance(self.lr_scheduler_kwargs, dict):
            decay = self.lr_scheduler_kwargs.get('num_decay_steps', 0)
            steps = isinstance(decay, int) and not isinstance(decay, bool) and decay >= 0
            if not (steps or isinstance(decay, float) and 0 < decay < 1):
                raise ValueError(
                    f'num_decay_steps of warmup_stable_decay must be a number of steps or a share of the steps below '
                    f'1, got {decay!r}'
                )
        assert isinstance(self.accelerator_config, AcceleratorConfig)  # resolved by TrainingArguments.__post_init__
        if self.accelerator_config.split_batches:
            raise ValueError(
                'accelerator_config.split_batches splits each batch across the processes, but global_batch_size and '
                'the logged batch_size, consumed_samples and samples_per_second take per_device_train_batch_size as '
                'the blocks that each process reads; leave split_batches off'
            )
        self._check_learning_rate_multipliers()
        if self.use_muon and OptimizerNames(self.optim).value not in MUON_COMPANION_OPTIMIZERS:
            # The others take the model or build their own parameter groups, which the split would bypass.
            raise ValueError(
                f'use_muon supports optim in {sorted(MUON_COMPANION_OPTIMIZERS)}, got '
                f'{OptimizerNames(self.optim).value!r}'
            )

    def _check_learning_rate_multipliers(self) -> None:
        multipliers = self.learning_rate_multipliers
        if multipliers is None:
            return
        if not isinstance(multipliers, dict) or not all(
            isinstance(value, (int, float)) and not isinstance(value, bool) for value in multipliers.values()
        ):
            raise ValueError(f'learning_rate_multipliers must map component names to numbers, got {multipliers!r}')
        bad = {name: value for name, value in multipliers.items() if not (math.isfinite(value) and value > 0)}
        if bad:
            raise ValueError(f'learning_rate_multipliers must be positive and finite, got {bad}')
        if OptimizerNames(self.optim).value not in MUON_COMPANION_OPTIMIZERS:
            # The others take the model or build their own parameter groups, which the split would bypass.
            raise ValueError(
                f'learning_rate_multipliers supports optim in {sorted(MUON_COMPANION_OPTIMIZERS)}, got '
                f'{OptimizerNames(self.optim).value!r}'
            )
        self.learning_rate_multipliers = {name: float(value) for name, value in multipliers.items()}

    def tensor_parallel_size(self) -> int:
        """Processes that read one batch together, by which the world size is divided to get the data-parallel
        processes for `global_batch_size`: `parallelism_config.tp_size`, 1 without it (see `staticlm.tensor_parallel`).

        Raises:
            ValueError: The DeepSpeed config sets `tensor_parallel.autotp_size` to anything but 1: StaticLM's tensor
                parallelism is `parallelism_config.tp_size`, not DeepSpeed AutoTP.
        """
        tensor_parallel = autotp_size(load_deepspeed_config(self.deepspeed))
        if tensor_parallel != 1:
            raise ValueError(
                f'DeepSpeed AutoTP (tensor_parallel.autotp_size {tensor_parallel}) is not supported by StaticLM '
                'models; set parallelism_config.tp_size instead, without deepspeed'
            )
        return 1 if self.parallelism_config is None else self.parallelism_config.tp_size

    def _check_tensor_parallel(self) -> None:
        config = self.parallelism_config
        tp_size = 1 if config is None else config.tp_size
        if config is None or tp_size == 1:
            return
        others = {
            name: getattr(config, name)
            for name in ('dp_replicate_size', 'dp_shard_size', 'cp_size', 'sp_size')
            if getattr(config, name) != 1
        }
        problems = [f'{", ".join(f"{k}={v}" for k, v in others.items())}: only tp_size is supported'] if others else []
        if world_size() != tp_size:
            problems.append(
                f'tp_size ({tp_size}) must equal the number of processes ({world_size()}): the processes of one '
                'tensor-parallel group read one batch, and data parallelism beside it is not supported'
            )
        if self.use_muon:
            problems.append('use_muon orthogonalizes whole weight matrices, which tensor parallelism splits')
        if self.deepspeed is not None:
            problems.append('deepspeed wraps the model in its own engine')
        if self.torch_compile:
            problems.append('torch_compile has not been checked with the split model')
        # transformers saves the split weights, but neither it nor accelerate loads them back into the split model.
        if self.save_strategy != 'no' and not self.save_only_model:
            problems.append(
                'a run split this way cannot resume from a checkpoint; set save_strategy no, or save_only_model true '
                'for checkpoints of the weights alone'
            )
        if self.resume_from_checkpoint is not None:
            problems.append('a run split this way cannot resume from a checkpoint')
        if not is_accelerate_available(ACCELERATE_FOR_TENSOR_PARALLEL):
            problems.append(f'needs accelerate>={ACCELERATE_FOR_TENSOR_PARALLEL}')
        if problems:
            raise ValueError(f'parallelism_config.tp_size={tp_size}: ' + '; '.join(problems))

    def _set_per_device_batch_size(self, global_batch_size: int) -> None:
        if global_batch_size < 1:
            raise ValueError(f'global_batch_size must be a positive integer, got {global_batch_size!r}')
        if self.per_device_train_batch_size != TrainingArguments.per_device_train_batch_size:
            raise ValueError(
                'set global_batch_size or per_device_train_batch_size, not both (leave per_device_train_batch_size '
                f'at its default {TrainingArguments.per_device_train_batch_size})'
            )
        if self.auto_find_batch_size:
            raise ValueError(
                'auto_find_batch_size halves per_device_train_batch_size after running out of memory, '
                'which would shrink global_batch_size; use gradient_accumulation_steps instead'
            )
        self.per_device_train_batch_size = per_device_batch_size(
            global_batch_size,
            world_size() // self.tensor_parallel_size(),
            self.gradient_accumulation_steps,
        )
