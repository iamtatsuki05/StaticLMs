from pathlib import Path
from typing import Any

import pytest
import yaml

from staticlms.cli.arguments import ArgumentsError
from staticlms.data import DataArguments
from staticlms_research.eval_metrics import ResearchEvalArguments
from staticlms_research.evaluate import parse_arguments

REQUIRED = {'model_name_or_path': 'model', 'validation_file': 'valid.txt', 'output_file': 'eval.json'}
EVALUATOR = {'evaluator_name_or_path': 'evaluator'}


def _parse(tmp_path: Path, config: dict[str, Any], *flags: str) -> tuple[ResearchEvalArguments, DataArguments]:
    path = tmp_path / 'eval.yaml'
    path.write_text(yaml.safe_dump(config))
    return parse_arguments([str(path), *flags])


def test_the_research_options_default_to_off() -> None:
    args, _ = parse_arguments([f'--{name}={value}' for name, value in REQUIRED.items()])
    assert (args.noise_ratios, args.greedy, args.flow_steps) == ([], False, [32, 8])


def test_flags_override_the_config_file(tmp_path: Path) -> None:
    args, _ = _parse(tmp_path, REQUIRED | EVALUATOR | {'flow_steps': [4]}, '--flow_steps', '2', '1')
    assert args.flow_steps == [2, 1]


def test_integer_noise_ratios_name_their_metrics_as_floats(tmp_path: Path) -> None:
    args = _parse(tmp_path, REQUIRED | {'noise_ratios': [1]})[0]
    assert [f'ce_noise{ratio}' for ratio in args.noise_ratios] == ['ce_noise1.0']


@pytest.mark.parametrize(
    'overrides',
    [{'flow_steps': [0]}, {'flow_steps': [8, 8]}, {'temperatures': [1.0, 1]}, {'max_new_tokens': 1}],
)
def test_bad_settings_are_rejected(tmp_path: Path, overrides: dict[str, Any]) -> None:
    with pytest.raises(ArgumentsError):
        _parse(tmp_path, REQUIRED | overrides)


def test_a_bool_for_a_step_count_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(ArgumentsError, match=r'flow_steps: a bool is not a number \(got \[4, True\]\)'):
        _parse(tmp_path, REQUIRED | EVALUATOR | {'flow_steps': [4, True]})


def test_a_file_value_that_is_no_value_of_its_type_is_an_error_naming_the_argument(tmp_path: Path) -> None:
    with pytest.raises(ArgumentsError, match='flow_steps.0: Input should be a valid integer, got a number with a'):
        _parse(tmp_path, REQUIRED | EVALUATOR | {'flow_steps': [4.5]})


@pytest.mark.parametrize(
    ('config', 'unused'),
    [
        ({'flow_steps': [4], 'evaluator_name_or_path': None}, "'flow_steps'"),
        ({'max_new_tokens': 8}, "'max_new_tokens'"),
    ],
)
def test_generation_arguments_need_an_evaluator(tmp_path: Path, config: dict[str, Any], unused: str) -> None:
    with pytest.raises(
        ArgumentsError, match=rf'\(eval\): \[{unused}\] only apply to generation, which needs evaluator_name_or_path'
    ):
        _parse(tmp_path, REQUIRED | config)


def test_a_dataset_name_replaces_the_validation_file() -> None:
    flags = ['--model_name_or_path=model', '--output_file=eval.json', '--dataset_name=Salesforce/wikitext']
    assert parse_arguments(flags)[1].dataset_name == 'Salesforce/wikitext'
    with pytest.raises(ArgumentsError, match=r'\(data\): set dataset_name, validation_file or validation_blocks'):
        parse_arguments(flags[:2])
