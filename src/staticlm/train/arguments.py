"""Arguments of `staticlm-train`, in the form of transformers' `run_clm.py`: three dataclasses read by `HfArgumentParser`.

`parse_arguments` reads an optional flat YAML, JSON or TOML file whose keys are the dataclass fields, then the
command-line flags, which take precedence.
"""

import argparse
import json
import os
import tomllib
from collections.abc import Callable
from dataclasses import dataclass, field, fields
from pathlib import Path
from types import UnionType
from typing import Any, NamedTuple, Union, get_args, get_origin, get_type_hints

import yaml
from transformers import HfArgumentParser, TrainingArguments
from transformers.hf_argparser import DataClassType
from transformers.trainer_utils import SaveStrategy, SchedulerType
from transformers.training_args import OptimizerNames
from transformers.utils import strtobool

from staticlm.data.language_modeling import FILE_BUILDERS, DataArguments
from staticlm.train.distributed import (
    check_deepspeed_config,
    data_parallel_size,
    load_deepspeed_config,
    per_device_batch_size,
)
from staticlm.train.records import DEFAULT_MAX_PATCH_BYTES, MetaField
from staticlm.train.schedulers import CUSTOM_SCHEDULERS
from staticlm.train.tracking import TrackerExtra, default_run_name

CONFIG_FILE_LOADERS: dict[str, Callable[[str], Any]] = {
    '.yaml': yaml.safe_load,
    '.yml': yaml.safe_load,
    '.json': json.loads,
    '.toml': tomllib.loads,
}
"""How `read_arguments` reads a config file, by its suffix."""
YAML_SUFFIXES = ('.yaml', '.yml')
DEFAULT_RECORDED_ENVIRONMENT = [
    'SLURM_JOB_ID',
    'SLURM_JOB_NAME',
    'SLURM_ARRAY_JOB_ID',
    'SLURM_ARRAY_TASK_ID',
    'SLURM_JOB_PARTITION',
    'SLURM_JOB_NUM_NODES',
    'SLURM_NTASKS',
    'SLURM_GPUS_ON_NODE',
    'SLURM_CPUS_PER_TASK',
    'CUDA_VISIBLE_DEVICES',
    'WORLD_SIZE',
    'LOCAL_WORLD_SIZE',
]
SECRET_NAME_PARTS = ('TOKEN', 'KEY', 'SECRET', 'PASSWORD', 'PASSWD', 'CREDENTIAL', 'AUTH')


@dataclass
class ModelArguments:
    """Which model to train from scratch, and the static table it holds."""

    static_model_name_or_path: str = field(
        metadata={
            'help': 'model2vec model (Hub id such as minishlab/potion-base-8M, or local directory) whose embedding '
            "matrix is the static table and whose tokenizer is saved with the model. The table sets the config's "
            'vocab_size and embedding_size.'
        }
    )
    static_model_revision: str | None = field(
        default=None,
        metadata={
            'help': 'Branch, tag or commit of static_model_name_or_path on the Hub, to pin the table and tokenizer. '
            'Not allowed with a local directory.'
        },
    )
    output_static_model_name_or_path: str | None = field(
        default=None,
        metadata={
            'help': 'model2vec model whose embedding matrix is a separate output table, scored against by '
            'output_embedding=static, static_small or static_init in place of the input table (for example '
            'minishlab/potion-base-2M beside minishlab/potion-base-8M). Its tokenizer must give every token the id '
            "that static_model_name_or_path gives it. Sets the config's output_embedding_size. "
            'static_table_random_seed does not apply to it.'
        },
    )
    output_static_model_revision: str | None = field(
        default=None,
        metadata={
            'help': 'Branch, tag or commit of output_static_model_name_or_path on the Hub. Not allowed with a local '
            'directory.'
        },
    )
    config_name: str | None = field(
        default=None,
        metadata={'help': 'Model config JSON file (see config/model/). Its model_type picks the model class.'},
    )
    model_type: str = field(
        default='static_lm',
        metadata={'help': 'Model type whose default config is used when config_name is not set.'},
    )
    config_overrides: str | None = field(
        default=None,
        metadata={
            'help': 'Comma-separated key=value pairs applied to the config after it is loaded, for example '
            'input_embedding=static,output_embedding=static. For a research model these also set its layers.'
        },
    )
    text_config_overrides: str | None = field(
        default=None,
        metadata={
            'help': "Comma-separated key=value pairs applied to a static_lm model's text_config (the Transformer), "
            'for example n_layer=4 for GPT-2. config_overrides cannot reach into text_config.'
        },
    )
    static_table_random_seed: int | None = field(
        default=None,
        metadata={'help': 'Replace the static table with Gaussian noise from this seed (control condition).'},
    )


@dataclass
class DataTrainingArguments(DataArguments):
    """The text a model is trained (and evaluated during training) on, as blocks, and whether the blocks are masked."""

    train_file: str | None = field(
        default=None,
        metadata={
            'help': f'Text file to train on, with an extension in {sorted(FILE_BUILDERS)}; local, or an hf:// path. '
            'The column text is read, or the first column if there is none.'
        },
    )
    max_train_samples: int | None = field(
        default=None,
        metadata={
            'help': 'Train only on this many blocks, the first ones of the training data. With packing, the first '
            'rows, which hold the longest texts of the first batches of 1,000 texts.'
        },
    )
    mlm: bool = field(
        default=False,
        metadata={
            'help': 'Train a masked language model (AutoModelForMaskedLM, for a bidirectional Transformer such as '
            'bert) on blocks masked by DataCollatorForLanguageModeling, instead of a causal language model.'
        },
    )
    mlm_probability: float = field(
        default=0.15,
        metadata={
            'help': 'Share of tokens to predict when mlm is set; the collator turns 80 percent of them into [MASK], 10 '
            'percent into a random token and leaves 10 percent. Special tokens are never chosen.'
        },
    )

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.dataset_name is None and self.train_file is None:
            raise ValueError('set dataset_name or train_file')
        if self.max_train_samples is not None and self.max_train_samples < 1:
            raise ValueError(f'max_train_samples must be positive, got {self.max_train_samples}')
        if not self.mlm and self.mlm_probability != DataTrainingArguments.mlm_probability:
            raise ValueError(f'mlm_probability={self.mlm_probability} applies only with mlm=true')
        if self.mlm and not self.packing_mask_document_starts:
            raise ValueError('packing_mask_document_starts applies only to a causal language model, not with mlm=true')

    def data_files(self) -> dict[str, str]:
        files = super().data_files()
        return files if self.train_file is None else {'train': self.train_file} | files


MUON_COMPANION_OPTIMIZERS = frozenset({'adamw_torch', 'adamw_torch_fused', 'adafactor', 'sgd'})
"""Values of `optim` that `use_muon` can pair with Muon."""


@dataclass
class StaticLMTrainingArguments(TrainingArguments):
    """`TrainingArguments` with staticlm's batch, optimizer, schedule, checkpoint and run-record options.

    `custom_lr_scheduler` selects a schedule from `staticlm.train.schedulers.CUSTOM_SCHEDULERS` (for example
    `prelim_cosine`) in place of `lr_scheduler_type`, `decay_all_parameters` applies weight decay to every
    parameter instead of skipping biases and LayerNorm weights, and `log_spaced_saves` saves checkpoints at
    llm-jp Megatron-LM's log-spaced steps instead of every `save_steps`. `use_muon` trains the weight matrices
    with Muon (`muon_learning_rate`, `muon_momentum`) and the rest with `optim`. `logging_nan_inf_filter` defaults to
    false, so that no step waits for the GPU to check its loss.
    """

    global_batch_size: int | None = field(
        default=None,
        metadata={
            'help': 'Blocks per optimizer step over all processes. Sets per_device_train_batch_size to '
            'global_batch_size / (data-parallel processes x gradient_accumulation_steps); leave '
            'per_device_train_batch_size at its default when you set this.'
        },
    )
    custom_lr_scheduler: str | None = field(
        default=None,
        metadata={
            'help': f'Schedule from {sorted(CUSTOM_SCHEDULERS)} used in place of lr_scheduler_type. '
            'Leave lr_scheduler_type and lr_scheduler_kwargs unset when you set this.'
        },
    )
    decay_all_parameters: bool = field(
        default=False, metadata={'help': 'Apply weight decay to biases and LayerNorm weights too.'}
    )
    log_spaced_saves: bool = field(
        default=False,
        metadata={
            'help': 'Save at steps 1-9, every 10 to 90, every 100 to 9,900, then every 1,000, and at the last step, '
            'in place of every save_steps. Needs save_strategy=steps.'
        },
    )

    logging_nan_inf_filter: bool = field(
        default=False,
        metadata={
            'help': "The Trainer's option, false by default in staticlm (true in the Trainer). When true, every step "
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
        default=0.02, metadata={'help': 'Peak learning rate of Muon; the schedule scales it like learning_rate.'}
    )
    muon_momentum: float = field(default=0.95, metadata={'help': 'Momentum of Muon.'})

    save_run_records: bool = field(
        default=True,
        metadata={'help': 'Write config.yaml, run_meta.json and progress.jsonl to <output_dir>/_staticlm/.'},
    )
    run_records_exclude: list[str] = field(
        default_factory=list,
        metadata={'help': f'run_meta.json sections to leave out, from {[m.value for m in MetaField]}.'},
    )
    run_records_environment: list[str] = field(
        default_factory=lambda: list(DEFAULT_RECORDED_ENVIRONMENT),
        metadata={'help': 'Environment variables to record when set. Names that look like credentials are rejected.'},
    )
    run_records_max_patch_bytes: int = field(
        default=DEFAULT_MAX_PATCH_BYTES,
        metadata={'help': 'Longest uncommitted.patch to write; a longer diff is cut and run_meta.json says so.'},
    )
    tracker_extra_run_meta: list[str] = field(
        default_factory=list,
        metadata={
            'help': 'run_meta.json items to send to W&B and TensorBoard on top of the default, from '
            f'{[e.value for e in TrackerExtra]}.'
        },
    )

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
                "staticlm's checks; pass the DeepSpeed config with the deepspeed argument instead"
            )
        if self.deepspeed is not None:
            deepspeed_config = load_deepspeed_config(self.deepspeed)
            assert deepspeed_config is not None
            check_deepspeed_config(deepspeed_config)
        self._check_run_records()
        if self.global_batch_size is not None:
            self._set_per_device_batch_size(self.global_batch_size)
        super().__post_init__()
        if self.use_muon and OptimizerNames(self.optim).value not in MUON_COMPANION_OPTIMIZERS:
            # The others take the model or build their own parameter groups, which the split would bypass.
            raise ValueError(
                f'use_muon supports optim in {sorted(MUON_COMPANION_OPTIMIZERS)}, got '
                f'{OptimizerNames(self.optim).value!r}'
            )
        if self.log_spaced_saves and self.save_strategy != SaveStrategy.STEPS:
            raise ValueError(
                f'log_spaced_saves needs save_strategy=steps, got {SaveStrategy(self.save_strategy).value!r}'
            )
        # load_best_model_at_end sets metric_for_best_model in super().__post_init__().
        if self.log_spaced_saves and self.metric_for_best_model is not None:
            raise ValueError(
                'log_spaced_saves cannot be combined with load_best_model_at_end or metric_for_best_model: the best '
                'evaluation step is usually not a saved step, so the Trainer would keep or load another checkpoint'
            )
        if self.log_spaced_saves and self.save_total_limit is not None:
            raise ValueError(
                'log_spaced_saves cannot be combined with save_total_limit, which deletes the early checkpoints '
                'that log-spaced saving is for'
            )
        if self.custom_lr_scheduler is None:
            return
        if self.custom_lr_scheduler not in CUSTOM_SCHEDULERS:
            raise ValueError(
                f'unknown custom_lr_scheduler {self.custom_lr_scheduler!r}, choose from {sorted(CUSTOM_SCHEDULERS)}'
            )
        if self.lr_scheduler_type != SchedulerType(TrainingArguments.lr_scheduler_type):
            raise ValueError(
                f'custom_lr_scheduler={self.custom_lr_scheduler!r} replaces lr_scheduler_type, '
                f'but lr_scheduler_type is also set to {SchedulerType(self.lr_scheduler_type).value!r}'
            )
        if self.lr_scheduler_kwargs:
            raise ValueError(
                f'custom_lr_scheduler={self.custom_lr_scheduler!r} takes no lr_scheduler_kwargs, '
                f'got {self.lr_scheduler_kwargs!r}'
            )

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
            data_parallel_size(load_deepspeed_config(self.deepspeed)),
            self.gradient_accumulation_steps,
        )

    def _check_run_records(self) -> None:
        for name in self.run_records_environment:
            if any(part in name.upper() for part in SECRET_NAME_PARTS):
                raise ValueError(f'{name!r} looks like a credential; run records never store such variables')
        for section in self.run_records_exclude:
            MetaField(section)
        for extra in self.tracker_extra_run_meta:
            TrackerExtra(extra)
        if self.run_records_max_patch_bytes < 0:
            raise ValueError(f'run_records_max_patch_bytes must be >= 0, got {self.run_records_max_patch_bytes}')


class ParsedArguments(NamedTuple):
    """What `parse_arguments` returns: the three dataclasses and the arguments as given, for the run records."""

    model_args: ModelArguments
    data_args: DataTrainingArguments
    training_args: StaticLMTrainingArguments
    given: dict[str, Any]


SCALAR_CHECKS: dict[Any, Callable[[Any], bool]] = {
    bool: lambda value: isinstance(value, bool),
    int: lambda value: isinstance(value, int) and not isinstance(value, bool),
    # YAML reads 1 as an int, which is a valid float; a bool is an int in Python but never a number here.
    float: lambda value: isinstance(value, int | float) and not isinstance(value, bool),
    str: lambda value: isinstance(value, str),
}


def value_check(hint: Any) -> Callable[[Any], bool] | None:
    """Test of whether a value has the declared type `hint`, or `None` for a type it cannot decide.

    Decided are bool, int, float and str, their `| None` forms, and lists and dicts of them. Other types (enums
    given by name, unions such as `dict | str`) are left to the dataclass.
    """
    if hint in SCALAR_CHECKS:
        return SCALAR_CHECKS[hint]
    origin, args = get_origin(hint), get_args(hint)
    if origin in (Union, UnionType) and len(args) == 2 and type(None) in args:
        inner = value_check(next(arg for arg in args if arg is not type(None)))
        return None if inner is None else lambda value: value is None or inner(value)
    if origin is list and len(args) == 1 and args[0] in SCALAR_CHECKS:
        item = SCALAR_CHECKS[args[0]]
        return lambda value: isinstance(value, list) and all(item(x) for x in value)
    if origin is dict and len(args) == 2 and all(arg in SCALAR_CHECKS for arg in args):
        key, item = SCALAR_CHECKS[args[0]], SCALAR_CHECKS[args[1]]
        return lambda value: isinstance(value, dict) and all(key(k) and item(x) for k, x in value.items())
    return None


def check_value_types(parser: HfArgumentParser, given: dict[str, Any], yaml_file: bool) -> None:
    """Raise `ValueError` for a value whose type is not its field's, as `value_check` decides it.

    `parse_dict` passes values to the dataclasses unconverted, so a file's `bf16: "false"` would be a true string.
    `yaml_file` adds to the message for a string how YAML reads numbers.
    """
    for dataclass_type in parser.dataclass_types:
        hints = get_type_hints(dataclass_type)
        for dataclass_field in fields(dataclass_type):
            name = dataclass_field.name
            check = value_check(hints[name])
            if name not in given or check is None or check(given[name]):
                continue
            hint, value = hints[name], given[name]
            expected = hint.__name__ if isinstance(hint, type) else str(hint)
            message = f'{name} must be {expected}, got {value!r} ({type(value).__name__})'
            if yaml_file and isinstance(value, str):
                message += '; YAML reads quoted values and numbers such as 1e-3 as strings (write 1.0e-3)'
            raise ValueError(message)


def read_arguments(parser: HfArgumentParser, argv: list[str]) -> tuple[str | None, dict[str, Any]]:
    """Read `[CONFIG_FILE] [--flag value ...]` into one mapping from argument name to value, for `parser.parse_dict`.

    `CONFIG_FILE` is a flat YAML (`.yaml`, `.yml`), JSON (`.json`) or TOML (`.toml`) mapping from argument name to
    value, read by its suffix. Flags override its values. A file the format cannot parse, an unknown key or flag, and
    a value whose type is not its field's (see `check_value_types`) are errors.

    Returns:
        The config file (`None` without one) and the arguments as given, without the defaults.
    """
    suffix = Path(argv[0]).suffix if argv else ''
    config_file = argv[0] if suffix in CONFIG_FILE_LOADERS else None
    given: dict[str, Any] = {}
    if config_file is not None:
        try:
            given = CONFIG_FILE_LOADERS[suffix](Path(config_file).read_text(encoding='utf-8'))
        except (yaml.YAMLError, json.JSONDecodeError, tomllib.TOMLDecodeError) as error:
            raise ValueError(f'cannot parse {config_file}: {error}') from error
        if not isinstance(given, dict):
            raise TypeError(f'{config_file} must hold a mapping of argument names to values')
        # Checked before parse_dict, which would first fail on the required arguments a stale file lacks.
        unknown = given.keys() - {action.dest for action in parser._actions}
        if unknown:
            raise ValueError(f'{config_file} has keys not used by the HfArgumentParser: {sorted(unknown)}')
        argv = argv[1:]
    if not {'-h', '--help'} & set(argv):
        # The flags must come out of argparse alone, so that the file's values only yield to flags actually given.
        for action in parser._actions:
            action.default, action.required = argparse.SUPPRESS, False
    given |= vars(parser.parse_args(argv))
    check_value_types(parser, given, yaml_file=suffix in YAML_SUFFIXES)
    return config_file, given


def parse_arguments(argv: list[str]) -> ParsedArguments:
    """Parse `[CONFIG_FILE] [--flag value ...]` into the three argument dataclasses, as `read_arguments` reads them.

    Unless `run_name` is given, the run is named `<config file stem>_<date-time>_<job id>`.
    """
    parser = HfArgumentParser(
        [DataClassType(cls) for cls in (ModelArguments, DataTrainingArguments, StaticLMTrainingArguments)]
    )
    config_file, given = read_arguments(parser, argv)
    if 'global_batch_size' in given and 'per_device_train_batch_size' in given:
        raise ValueError('set global_batch_size or per_device_train_batch_size, not both')
    given.setdefault('run_name', default_run_name(config_file))
    model_args, data_args, training_args = parser.parse_dict(given)
    return ParsedArguments(model_args, data_args, training_args, given)
