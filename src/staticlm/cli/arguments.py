"""Arguments of `staticlm-train`, in the form of transformers' `run_clm.py`: three dataclasses read by `HfArgumentParser`.

`parse_arguments` reads an optional flat YAML, JSON or TOML file whose keys are the dataclass fields, then the
command-line flags, which take precedence.
"""

import argparse
import json
import tomllib
from collections.abc import Callable
from dataclasses import dataclass, field, fields
from pathlib import Path
from types import UnionType
from typing import Any, NamedTuple, Union, get_args, get_origin, get_type_hints

import yaml
from transformers import HfArgumentParser
from transformers.hf_argparser import DataClassType

from staticlm.data import FILE_BUILDERS, DataArguments
from staticlm.training_args import StaticLMTrainingArguments

CONFIG_FILE_LOADERS: dict[str, Callable[[str], Any]] = {
    '.yaml': yaml.safe_load,
    '.yml': yaml.safe_load,
    '.json': json.loads,
    '.toml': tomllib.loads,
}
"""How `read_arguments` reads a config file, by its suffix."""
YAML_SUFFIXES = ('.yaml', '.yml')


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
            'input_embedding=static,output_embedding=static.'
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


class ParsedArguments(NamedTuple):
    """What `parse_arguments` returns: the three dataclasses."""

    model_args: ModelArguments
    data_args: DataTrainingArguments
    training_args: StaticLMTrainingArguments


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


def read_arguments(parser: HfArgumentParser, argv: list[str]) -> dict[str, Any]:
    """Read `[CONFIG_FILE] [--flag value ...]` into one mapping from argument name to value, for `parser.parse_dict`.

    `CONFIG_FILE` is a flat YAML (`.yaml`, `.yml`), JSON (`.json`) or TOML (`.toml`) mapping from argument name to
    value, read by its suffix. Flags override its values. A file the format cannot parse, an unknown key or flag, and
    a value whose type is not its field's (see `check_value_types`) are errors.

    Returns:
        The arguments as given, without the defaults.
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
    return given


def parse_arguments(argv: list[str]) -> ParsedArguments:
    """Parse `[CONFIG_FILE] [--flag value ...]` into the three argument dataclasses, as `read_arguments` reads them."""
    parser = HfArgumentParser(
        [DataClassType(cls) for cls in (ModelArguments, DataTrainingArguments, StaticLMTrainingArguments)]
    )
    given = read_arguments(parser, argv)
    if 'global_batch_size' in given and 'per_device_train_batch_size' in given:
        raise ValueError('set global_batch_size or per_device_train_batch_size, not both')
    model_args, data_args, training_args = parser.parse_dict(given)
    return ParsedArguments(model_args, data_args, training_args)
