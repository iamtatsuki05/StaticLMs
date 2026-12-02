import json
from pathlib import Path
from typing import Any

import pytest

from staticlm.train.arguments import parse_arguments
from tests.staticlm.config_files import to_toml
from tests.staticlm.train.conftest import Parse

SUFFIXES = ['.yaml', '.json', '.toml']


@pytest.mark.parametrize('suffix', SUFFIXES)
@pytest.mark.parametrize(
    ('key', 'value', 'expected'),
    [
        ('bf16', 'false', 'bf16 must be bool'),
        ('learning_rate', '1e-3', 'learning_rate must be float'),
        ('seed', '3', 'seed must be int'),
        ('max_steps', True, 'max_steps must be int'),
        ('weight_decay', False, 'weight_decay must be float'),
        ('label_names', 'labels', r'label_names must be list\[str\] \| None'),
        ('static_table_random_seed', 1.5, r'static_table_random_seed must be int \| None'),
    ],
)
def test_a_file_value_of_the_wrong_type_is_an_error(
    train_config: dict[str, Any], parse: Parse, key: str, value: Any, expected: str, suffix: str
) -> None:
    with pytest.raises(ValueError, match=expected):
        parse(train_config | {key: value}, suffix=suffix)


@pytest.mark.parametrize(('suffix', 'hinted'), [('.yaml', True), ('.json', False), ('.toml', False)])
def test_only_a_yaml_file_gets_the_yaml_number_hint(
    train_config: dict[str, Any], parse: Parse, suffix: str, hinted: bool
) -> None:
    with pytest.raises(ValueError) as error:
        parse(train_config | {'learning_rate': '1e-3'}, suffix=suffix)
    assert ('write 1.0e-3' in str(error.value)) == hinted


def test_ints_are_floats_and_undecided_types_pass_as_before(train_config: dict[str, Any], parse: Parse) -> None:
    config = train_config | {'learning_rate': 1, 'lr_scheduler_kwargs': '{}', 'save_strategy': 'steps'}
    del config['custom_lr_scheduler']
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
    with pytest.raises(ValueError, match=rf"keys not used by the HfArgumentParser: \['{key}'\]"):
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
    with pytest.raises(ValueError, match=r"keys not used by the HfArgumentParser: \['max_step'\]"):
        parse(train_config | {'max_step': 7}, suffix=suffix)


@pytest.mark.parametrize('suffix', SUFFIXES)
def test_dict_arguments_read_the_same_in_every_format(train_config: dict[str, Any], parse: Parse, suffix: str) -> None:
    del train_config['custom_lr_scheduler']
    kwargs = {'num_decay_steps': 3, 'decay_type': 'linear', 'min_lr_ratio': 0.0}
    config = train_config | {'lr_scheduler_type': 'warmup_stable_decay', 'lr_scheduler_kwargs': kwargs}
    assert parse(config, suffix=suffix).training_args.lr_scheduler_kwargs == kwargs


def test_a_toml_inline_table_is_a_dict(train_config: dict[str, Any], tmp_path: Path) -> None:
    del train_config['custom_lr_scheduler']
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
    with pytest.raises(ValueError, match=r'run_name must be str \| None, got datetime\.date'):
        parse_arguments([str(path)])


@pytest.mark.parametrize(
    ('name', 'text'),
    [('train.yaml', 'max_steps: [1\n'), ('train.json', '{"max_steps": 1,}'), ('train.toml', 'max_steps = \n')],
)
def test_a_syntax_error_names_the_file(tmp_path: Path, name: str, text: str) -> None:
    path = tmp_path / name
    path.write_text(text)
    with pytest.raises(ValueError, match=name):
        parse_arguments([str(path)])


@pytest.mark.parametrize(('name', 'text'), [('train.yaml', '- 1\n'), ('train.json', '[1]')])
def test_a_file_that_is_no_mapping_is_an_error(tmp_path: Path, name: str, text: str) -> None:
    path = tmp_path / name
    path.write_text(text)
    with pytest.raises(TypeError, match=f'{name} must hold a mapping'):
        parse_arguments([str(path)])
