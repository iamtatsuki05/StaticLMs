import re
from pathlib import Path
from typing import Any

import pytest
import yaml

from staticlms.cli.arguments import ArgumentsError, EvalArguments, parse_eval_arguments
from staticlms.data import DataArguments

REQUIRED = {'model_name_or_path': 'model', 'validation_file': 'valid.txt', 'output_file': 'eval.json'}
EVALUATOR = {'evaluator_name_or_path': 'evaluator'}


def _parse(tmp_path: Path, config: dict[str, Any], *flags: str) -> tuple[EvalArguments, DataArguments]:
    path = tmp_path / 'eval.yaml'
    path.write_text(yaml.safe_dump(config))
    return parse_eval_arguments([str(path), *flags])


def test_flags_override_the_config_file(tmp_path: Path) -> None:
    args, data = _parse(
        tmp_path, REQUIRED | EVALUATOR | {'max_eval_samples': 10, 'temperatures': [1.0]}, '--temperatures', '2', '0.5'
    )
    assert (data.max_eval_samples, args.temperatures) == (10, [2.0, 0.5])


def test_flags_alone_need_no_config_file() -> None:
    args, data = parse_eval_arguments([f'--{name}={value}' for name, value in REQUIRED.items()])
    assert (args.model_name_or_path, args.evaluator_name_or_path) == ('model', None)
    assert (data.validation_file, data.max_eval_samples, data.block_size) == ('valid.txt', None, None)


def test_a_dataset_name_replaces_the_validation_file() -> None:
    flags = ['--model_name_or_path=model', '--output_file=eval.json', '--dataset_name=Salesforce/wikitext']
    data = parse_eval_arguments([*flags, '--dataset_config_name=wikitext-103-raw-v1'])[1]
    assert (data.dataset_name, data.dataset_config_name, data.validation_file) == (
        'Salesforce/wikitext',
        'wikitext-103-raw-v1',
        None,
    )
    with pytest.raises(ArgumentsError, match=r'\(data\): set dataset_name, validation_file or validation_blocks'):
        parse_eval_arguments(flags[:2])


def test_a_token_file_of_the_old_pipeline_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(
        ArgumentsError, match=r"\(data\): valid\.bin must end in one of \['csv', 'json', 'jsonl', 'parquet', 'txt'\]"
    ):
        _parse(tmp_path, REQUIRED | {'validation_file': 'valid.bin'})


def test_keys_of_the_nested_layout_are_rejected(tmp_path: Path) -> None:
    old = {'model_path': 'model', 'eval_file': 'valid.bin', 'output_file': 'eval.json', 'generation': {}}
    with pytest.raises(ArgumentsError) as error:
        _parse(tmp_path, old)
    assert error.value.problems == [
        'eval_file: unknown argument',
        'generation: unknown argument',
        'model_path: unknown argument',
    ]


def test_an_argument_of_staticlms_train_gets_no_unrelated_suggestion(tmp_path: Path) -> None:
    with pytest.raises(ArgumentsError) as error:
        _parse(tmp_path, REQUIRED | {'learning_rate': 0.001, 'max_eval_sample': 4})
    assert error.value.problems == [
        'learning_rate: unknown argument',
        'max_eval_sample: unknown argument; did you mean max_eval_samples?',
    ]


@pytest.mark.parametrize(('key', 'value'), [('per_device_eval_batch_size', True), ('temperatures', [1.0, True])])
def test_a_bool_for_a_number_is_an_error(tmp_path: Path, key: str, value: Any) -> None:
    with pytest.raises(ArgumentsError) as error:
        _parse(tmp_path, REQUIRED | EVALUATOR | {key: value})
    assert error.value.problems == [f'{key}: a bool is not a number (got {value!r})']


@pytest.mark.parametrize(
    'flag', ['--eval_file=valid.bin', '--generation.prefix_length=8', '--max_windows=4', '--train_windows=epoch']
)
def test_old_flags_are_rejected(tmp_path: Path, flag: str) -> None:
    with pytest.raises(SystemExit):
        _parse(tmp_path, REQUIRED, flag)


@pytest.mark.parametrize('name', ['preprocess', 'postprocess'])
def test_a_text_processor_of_staticlms_serve_is_refused(tmp_path: Path, name: str) -> None:
    """Evaluation scores token ids; a server's text processing must not reach its scores, even from a shared
    config file."""
    with pytest.raises(ArgumentsError) as error:
        _parse(tmp_path, REQUIRED | EVALUATOR | {name: 'tests.text_processors:tag'})
    assert error.value.problems == [f'{name}: unknown argument']


def test_integer_temperatures_name_their_metrics_as_floats(tmp_path: Path) -> None:
    args = _parse(tmp_path, REQUIRED | EVALUATOR | {'temperatures': [1, 2]})[0]
    assert [f'sample_t{t}' for t in args.temperatures] == ['sample_t1.0', 'sample_t2.0']


@pytest.mark.parametrize(
    'overrides',
    [
        {'temperatures': [0.0]},
        {'temperatures': [1.0, 1]},
        {'max_new_tokens': 1},
        {'prefix_length': 0},
        {'max_eval_samples': 0},
        {'block_size': 0},
        {'per_device_eval_batch_size': 0},
        {'bootstrap_samples': 0},
    ],
)
def test_bad_settings_are_rejected(tmp_path: Path, overrides: dict[str, Any]) -> None:
    with pytest.raises(ArgumentsError):
        _parse(tmp_path, REQUIRED | overrides)


@pytest.mark.parametrize(
    ('key', 'value', 'expected'),
    [
        ('bf16', 'false', False),
        ('seed', '3', 3),
        ('temperatures', ['1e-3'], [0.001]),
    ],
)
def test_a_file_value_is_converted_to_the_type_of_its_argument(
    tmp_path: Path, key: str, value: Any, expected: Any
) -> None:
    assert getattr(_parse(tmp_path, REQUIRED | EVALUATOR | {key: value})[0], key) == expected


@pytest.mark.parametrize(
    ('key', 'value', 'expected'),
    [
        ('bf16', 'yes please', 'bf16: Input should be a valid boolean'),
        ('seed', 'many', 'seed: Input should be a valid integer'),
        ('temperatures', ['hot'], 'temperatures.0: Input should be a valid number'),
    ],
)
def test_a_file_value_that_is_no_value_of_its_type_is_an_error_naming_the_argument(
    tmp_path: Path, key: str, value: Any, expected: str
) -> None:
    with pytest.raises(ArgumentsError, match=expected):
        _parse(tmp_path, REQUIRED | EVALUATOR | {key: value})


@pytest.mark.parametrize(
    ('config', 'flags', 'unused'),
    [
        ({'max_new_tokens': 8}, (), "'max_new_tokens'"),
        ({}, ('--temperatures', '1.0'), "'temperatures'"),
    ],
)
def test_generation_arguments_need_an_evaluator(
    tmp_path: Path, config: dict[str, Any], flags: tuple[str, ...], unused: str
) -> None:
    with pytest.raises(
        ArgumentsError, match=rf'\(eval\): \[{unused}\] only apply to generation, which needs evaluator_name_or_path'
    ):
        _parse(tmp_path, REQUIRED | config, *flags)


@pytest.mark.parametrize(
    ('fields', 'unused'),
    [
        ({'max_new_tokens': 8}, "['max_new_tokens']"),
        ({'prefix_length': 16, 'temperatures': [0.8]}, "['prefix_length', 'temperatures']"),
    ],
)
def test_python_eval_arguments_reject_generation_fields_without_evaluator(fields: dict[str, Any], unused: str) -> None:
    with pytest.raises(
        ValueError, match=rf'{re.escape(unused)} only apply to generation, which needs evaluator_name_or_path'
    ):
        EvalArguments('model', 'eval.json', **fields)
