from typing import Any

import pytest

from tests.staticlm.train.conftest import Parse


@pytest.mark.parametrize(
    ('key', 'value', 'expected'),
    [
        ('bf16', 'false', 'bf16 must be bool'),
        ('learning_rate', '1e-3', r'learning_rate must be float, .* \(write 1\.0e-3\)'),
        ('seed', '3', 'seed must be int'),
        ('max_steps', True, 'max_steps must be int'),
        ('weight_decay', False, 'weight_decay must be float'),
        ('label_names', 'labels', r'label_names must be list\[str\] \| None'),
        ('static_table_random_seed', 1.5, r'static_table_random_seed must be int \| None'),
    ],
)
def test_a_file_value_of_the_wrong_type_is_an_error(
    train_config: dict[str, Any], parse: Parse, key: str, value: Any, expected: str
) -> None:
    with pytest.raises(ValueError, match=expected):
        parse(train_config | {key: value})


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
    ],
)
def test_removed_run_record_arguments_are_unknown_keys(train_config: dict[str, Any], parse: Parse, key: str) -> None:
    with pytest.raises(ValueError, match=rf"keys not used by the HfArgumentParser: \['{key}'\]"):
        parse(train_config | {key: False})
