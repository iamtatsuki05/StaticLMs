import dataclasses
import json
from pathlib import Path
from typing import Any

import pydantic.dataclasses
import pytest
from pydantic import TypeAdapter
from transformers import HfArgumentParser
from transformers.hf_argparser import DataClassType

from staticlms.cli import main
from staticlms.cli.arguments import TRAIN_GROUPS, ArgumentsError, argument_parser, parse_arguments, validate_arguments
from staticlms.training_args import StaticLMTrainingArguments
from tests.cli.conftest import Parse
from tests.config_files import to_toml, write_config

SUFFIXES = ['.yaml', '.json', '.toml']


@pytest.mark.parametrize('suffix', SUFFIXES)
@pytest.mark.parametrize(
    ('key', 'value', 'expected'),
    [
        ('bf16', 'false', False),
        ('bf16', 1, True),
        ('learning_rate', '1e-3', 0.001),
        ('seed', '3', 3),
        ('static_table_random_seed', 2.0, 2),
    ],
)
def test_a_file_value_is_converted_to_the_type_of_its_argument(
    train_config: dict[str, Any], parse: Parse, key: str, value: Any, expected: Any, suffix: str
) -> None:
    parsed = parse(train_config | {key: value}, suffix=suffix)
    group = next(group for group in parsed if hasattr(group, key))
    assert getattr(group, key) == expected
    assert type(getattr(group, key)) is type(expected)


@pytest.mark.parametrize('suffix', SUFFIXES)
@pytest.mark.parametrize(
    ('key', 'value', 'expected'),
    [
        ('bf16', 'yes please', "bf16: Input should be a valid boolean, unable to interpret input (got 'yes please')"),
        ('learning_rate', 'fast', 'learning_rate: Input should be a valid number, unable to parse string as a number'),
        ('label_names', 'labels', "label_names: Input should be a valid list (got 'labels')"),
        (
            'static_table_random_seed',
            1.5,
            'static_table_random_seed: Input should be a valid integer, got a number with a fractional part',
        ),
        ('max_train_samples', 0, 'max_train_samples: Input should be greater than or equal to 1 (got 0)'),
    ],
)
def test_a_file_value_that_is_no_value_of_its_type_is_an_error_naming_the_argument(
    train_config: dict[str, Any], parse: Parse, key: str, value: Any, expected: str, suffix: str
) -> None:
    with pytest.raises(ArgumentsError) as error:
        parse(train_config | {key: value}, suffix=suffix)
    assert error.value.problems[0].startswith(expected)


def test_every_wrong_value_is_reported_at_once(train_config: dict[str, Any], parse: Parse) -> None:
    config = train_config | {'learning_rate': 'fast', 'bf16': 'yes please', 'mlm_probability': 1.5}
    del config['static_model_name_or_path']
    with pytest.raises(ArgumentsError) as error:
        parse(config)
    assert [problem.split(':')[0] for problem in error.value.problems] == [
        'static_model_name_or_path',
        'mlm_probability',
        'learning_rate',
        'bf16',
    ]


def test_ints_are_floats_and_undecided_types_pass_as_before(train_config: dict[str, Any], parse: Parse) -> None:
    config = train_config | {'learning_rate': 1, 'lr_scheduler_kwargs': '{}', 'save_strategy': 'steps'}
    args = parse(config).training_args
    assert (args.learning_rate, args.lr_scheduler_kwargs, args.save_strategy) == (1, {}, 'steps')


@pytest.mark.parametrize(
    'key',
    [
        'save_run_records',
        'run_records_exclude',
        'run_records_environment',
        'run_records_max_patch_bytes',
        'tracker_extra_run_meta',
        'log_spaced_saves',
    ],
)
def test_removed_arguments_are_unknown_keys(train_config: dict[str, Any], parse: Parse, key: str) -> None:
    with pytest.raises(ArgumentsError, match=rf'{key}: unknown argument'):
        parse(train_config | {key: False})


@pytest.mark.parametrize(
    ('suffix', 'write'),
    [
        ('.json', lambda config: json.dumps(config)[:-1] + ', "learning_rate": 1e-3}'),
        ('.toml', lambda config: to_toml(config) + 'learning_rate = 1e-3\n'),
    ],
)
def test_json_and_toml_read_1e_3_as_a_number(
    train_config: dict[str, Any], tmp_path: Path, suffix: str, write: Any
) -> None:
    del train_config['learning_rate']
    path = tmp_path / f'train{suffix}'
    path.write_text(write(train_config))
    assert parse_arguments([str(path)]).training_args.learning_rate == 0.001


@pytest.mark.parametrize('suffix', SUFFIXES)
def test_flags_override_the_file(train_config: dict[str, Any], parse: Parse, suffix: str) -> None:
    args = parse(train_config, '--max_steps', '7', suffix=suffix).training_args
    assert (args.max_steps, args.learning_rate) == (7, 3e-3)


@pytest.mark.parametrize('suffix', SUFFIXES)
def test_an_unknown_key_is_an_error(train_config: dict[str, Any], parse: Parse, suffix: str) -> None:
    with pytest.raises(ArgumentsError, match='max_step: unknown argument; did you mean max_steps?'):
        parse(train_config | {'max_step': 7}, suffix=suffix)


@pytest.mark.parametrize('suffix', SUFFIXES)
def test_dict_arguments_read_the_same_in_every_format(train_config: dict[str, Any], parse: Parse, suffix: str) -> None:
    kwargs = {'num_decay_steps': 3, 'decay_type': 'linear', 'min_lr_ratio': 0.0}
    config = train_config | {'lr_scheduler_type': 'warmup_stable_decay', 'lr_scheduler_kwargs': kwargs}
    assert parse(config, suffix=suffix).training_args.lr_scheduler_kwargs == kwargs


def test_a_toml_inline_table_is_a_dict(train_config: dict[str, Any], tmp_path: Path) -> None:
    path = tmp_path / 'train.toml'
    path.write_text(
        to_toml(train_config)
        + 'lr_scheduler_type = "warmup_stable_decay"\n'
        + 'lr_scheduler_kwargs = {num_decay_steps = 3, decay_type = "linear"}\n'
    )
    kwargs = parse_arguments([str(path)]).training_args.lr_scheduler_kwargs
    assert kwargs == {'num_decay_steps': 3, 'decay_type': 'linear'}


def test_a_toml_date_is_not_a_string(train_config: dict[str, Any], tmp_path: Path) -> None:
    path = tmp_path / 'train.toml'
    path.write_text(to_toml(train_config) + 'run_name = 2026-12-02\n')
    with pytest.raises(ArgumentsError, match=r'run_name: Input should be a valid string \(got datetime\.date'):
        parse_arguments([str(path)])


@pytest.mark.parametrize(
    ('name', 'text', 'expected'),
    [
        ('train.yaml', 'max_steps: [1\n', 'cannot parse it'),
        ('train.json', '{"max_steps": 1,}', 'cannot parse it'),
        ('train.toml', 'max_steps = \n', 'cannot parse it'),
        ('train.yaml', '- 1\n', 'must hold a mapping of argument names to values'),
        ('train.json', '[1]', 'must hold a mapping of argument names to values'),
        ('missing.yaml', None, 'cannot read it: [Errno 2] No such file or directory'),
    ],
)
def test_a_config_file_that_cannot_be_read_is_an_error_naming_it(
    tmp_path: Path, name: str, text: str | None, expected: str
) -> None:
    path = tmp_path / name
    if text is not None:
        path.write_text(text)
    with pytest.raises(SystemExit) as exit_info:
        main(['train', str(path)])
    assert isinstance(exit_info.value.code, str)
    assert exit_info.value.code.startswith(f'error: invalid arguments\n  {path}: {expected}')


@pytest.mark.parametrize(
    ('change', 'expected'),
    [
        (
            {'learning_rate': 'fast', 'bf16': 'yes please'},
            [
                "learning_rate: Input should be a valid number, unable to parse string as a number (got 'fast')",
                "bf16: Input should be a valid boolean, unable to interpret input (got 'yes please')",
            ],
        ),
        (
            {'mlm': True, 'mlm_probability': 1.5, 'validation_split_percentage': 0},
            [
                'validation_split_percentage: Input should be greater than 0 (got 0)',
                'mlm_probability: Input should be less than or equal to 1 (got 1.5)',
            ],
        ),
        ({'learnig_rate': 0.001}, ['learnig_rate: unknown argument; did you mean learning_rate?']),
        (
            {'global_batch_size': 8, 'per_device_train_batch_size': 4},
            ['(training): set global_batch_size or per_device_train_batch_size, not both'],
        ),
        ({'packing_strategy': 'bfd'}, ['(data): packing_strategy applies only with packing=true']),
        ({'static_model_name_or_path': None}, ['static_model_name_or_path: Field required']),
    ],
    ids=['type', 'range', 'unknown', 'conflicting-batch-sizes', 'packing-option-without-packing', 'missing'],
)
def test_staticlms_train_exits_with_every_problem_by_name(
    train_config: dict[str, Any], tmp_path: Path, change: dict[str, Any], expected: list[str]
) -> None:
    config = {key: value for key, value in (train_config | change).items() if value is not None}
    with pytest.raises(SystemExit) as exit_info:
        main(['train', str(write_config(tmp_path / 'train.yaml', config))])
    assert exit_info.value.code == '\n'.join(['error: invalid arguments', *(f'  {line}' for line in expected)])


def test_a_type_adapter_built_after_the_parser_validates_the_declared_types(tmp_path: Path) -> None:
    # HfArgumentParser rewrites dict | str | None to str on the fields TrainingArguments shares with its subclasses.
    types = {f.name: f.type for f in dataclasses.fields(StaticLMTrainingArguments)}
    argument_parser(TRAIN_GROUPS.values())
    assert {f.name: f.type for f in dataclasses.fields(StaticLMTrainingArguments)} == types
    args = TypeAdapter(StaticLMTrainingArguments).validate_python(
        {'output_dir': str(tmp_path), 'use_cpu': True, 'lr_scheduler_kwargs': {'num_decay_steps': 3}}
    )
    assert args.lr_scheduler_kwargs == {'num_decay_steps': 3}


def test_arguments_validate_after_another_parser_rewrote_the_field_types(
    train_config: dict[str, Any], parse: Parse
) -> None:
    HfArgumentParser(
        [DataClassType(StaticLMTrainingArguments)]
    )  # rewrites dict | str | None to str on the shared fields
    config = train_config | {'lr_scheduler_kwargs': {'num_decay_steps': 3}, 'report_to': ['none']}
    assert parse(config).training_args.lr_scheduler_kwargs == {'num_decay_steps': 3}


@pytest.mark.parametrize(
    ('key', 'value'),
    [('max_steps', True), ('weight_decay', False), ('learning_rate', True), ('static_table_random_seed', False)],
)
def test_a_bool_for_a_number_is_an_error(train_config: dict[str, Any], parse: Parse, key: str, value: bool) -> None:
    # pydantic's lax mode would read true as 1: a one-step run, or a learning rate of 1.0.
    with pytest.raises(ArgumentsError) as error:
        parse(train_config | {key: value})
    assert error.value.problems == [f'{key}: a bool is not a number (got {value!r})']


def test_a_failed_assertion_in_a_post_init_is_a_bug_not_an_argument_error() -> None:
    @pydantic.dataclasses.dataclass
    class Group:
        def __post_init__(self) -> None:
            raise AssertionError('internal state')

    with pytest.raises(AssertionError, match='internal state'):
        validate_arguments({'group': Group}, {})
