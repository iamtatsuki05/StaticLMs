"""The `staticlm` command: `staticlm train`, `staticlm eval`, `staticlm serve` and `staticlm schema`."""

import dataclasses
import json
import re
import subprocess
import sys
import tomllib
from pathlib import Path
from typing import Any

import jsonschema
import pytest
import yaml
from transformers.training_args import trainer_log_levels

from staticlm.cli import main
from staticlm.cli.arguments import EVAL_GROUPS, TOKENIZE_GROUPS, TRAIN_GROUPS
from staticlm.evaluation import EvaluationResult
from tests.cli.test_evaluate import _lm_arguments
from tests.slow_parquet import REPO_ROOT

GROUPS = {'tokenize': TOKENIZE_GROUPS, 'train': TRAIN_GROUPS, 'eval': EVAL_GROUPS}


def _run(argv: list[str], capsys: pytest.CaptureFixture[str]) -> str:
    with pytest.raises(SystemExit) as exit_info:
        main(argv)
    assert exit_info.value.code == 0
    return capsys.readouterr().out


@pytest.mark.parametrize(
    ('command', 'headings'), [('train', ['Model:', 'Data:', 'Training:']), ('eval', ['Eval:', 'Data:'])]
)
def test_the_help_of_train_and_eval_has_a_short_usage_and_a_heading_per_group(
    command: str, headings: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    out = _run([command, '--help'], capsys)

    assert out.startswith(f'Usage: staticlm {command} [CONFIG] [--flag value ...]\n')
    assert [line for line in out.splitlines() if line in headings] == headings
    seed = {'train': 42, 'eval': 0}[command]
    assert re.search(rf'^  --seed SEED +\S.*\(default: {seed}\)$', out, re.MULTILINE)


def test_the_help_of_schema_and_of_the_command_name_their_choices(capsys: pytest.CaptureFixture[str]) -> None:
    assert _run(['schema', '--help'], capsys).startswith(
        'Usage: staticlm schema [-h] {tokenize,train,eval,serve,result}\n'
    )
    out = _run(['--help'], capsys)
    assert out.startswith('Usage: staticlm [-h] COMMAND ...\n')
    assert re.findall(r'^ {4}(\S+)', out, re.MULTILINE) == ['tokenize', 'train', 'eval', 'serve', 'schema']


def _schema(of: str, capsys: pytest.CaptureFixture[str]) -> dict[str, Any]:
    main(['schema', of])
    schema: dict[str, Any] = json.loads(capsys.readouterr().out)
    return schema


def _description(cls: type[Any], field: dataclasses.Field[Any]) -> str:
    info = getattr(cls, '__pydantic_fields__', {}).get(field.name)
    return info.description if info is not None else field.metadata['help'].replace('%%', '%')


@pytest.mark.parametrize('command', ['tokenize', 'train', 'eval'])
def test_the_schema_of_a_config_file_describes_every_argument_and_checks_the_bundled_configs(
    command: str, capsys: pytest.CaptureFixture[str]
) -> None:
    schema = _schema(command, capsys)

    jsonschema.Draft202012Validator.check_schema(schema)
    expected = {
        field.name: _description(cls, field)
        for cls in GROUPS[command].values()
        for field in dataclasses.fields(cls)
        if field.init
    }
    assert {name: field.get('description') for name, field in schema['properties'].items()} == expected
    validator = jsonschema.Draft202012Validator(schema)
    configs = sorted((REPO_ROOT / 'examples' / 'config' / command).glob('*.yaml'))
    assert configs
    for config in configs:
        assert not list(validator.iter_errors(yaml.safe_load(config.read_text()))), config
    assert not validator.is_valid({'learnig_rate': 0.001})
    # Flags can give what a file leaves out, as --model_name_or_path to examples/config/eval/lm.yaml.
    assert validator.is_valid({})
    defaults: dict[str, dict[str, Any]] = {
        'tokenize': {},
        'train': {'include_for_metrics': []},
        'eval': {'temperatures': [1.0, 0.7]},
    }
    expected_defaults = defaults[command]
    assert {name: schema['properties'][name].get('default') for name in expected_defaults} == expected_defaults


def test_the_schema_of_the_result_describes_every_field_and_checks_a_result(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from staticlm.cli.evaluate import evaluate

    schema = _schema('result', capsys)

    jsonschema.Draft202012Validator.check_schema(schema)
    assert schema['properties'].keys() == EvaluationResult.model_fields.keys()
    assert all(field.get('description') for field in schema['properties'].values())
    jsonschema.validate(evaluate(*_lm_arguments(tmp_path)).model_dump(mode='json'), schema)


def test_schema_takes_one_choice(capsys: pytest.CaptureFixture[str]) -> None:
    for argv in (['schema'], ['schema', 'training'], ['schema', 'train', 'eval']):
        with pytest.raises(SystemExit) as exit_info:
            main(argv)
        assert exit_info.value.code == 2
    assert 'unrecognized arguments: eval' in capsys.readouterr().err


@pytest.mark.parametrize('argv', [['--do_train', 'train', 'train.yaml'], ['--seed', '1', 'train', 'train.yaml']])
def test_a_flag_before_the_command_is_an_error_that_says_where_flags_go(
    argv: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    # Handed on, it would land ahead of the config file, which then would not be read as one.
    with pytest.raises(SystemExit) as exit_info:
        main(argv)
    assert exit_info.value.code == 2
    assert f'staticlm: error: {argv[0]}: flags go after the command: staticlm COMMAND [CONFIG] [--flag value ...]' in (
        capsys.readouterr().err
    )


@pytest.mark.parametrize(
    ('argv', 'expected'),
    [
        (
            ['schema'],
            'staticlm schema: error: the following arguments are required: {tokenize,train,eval,serve,result}',
        ),
        (
            ['schema', 'training'],
            "staticlm schema: error: argument {tokenize,train,eval,serve,result}: invalid choice: 'training'",
        ),
        (['schema', 'train', 'extra'], 'staticlm schema: error: unrecognized arguments: extra'),
    ],
)
def test_an_error_of_schema_names_its_choices_and_shows_its_usage(
    argv: list[str], expected: str, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as exit_info:
        main(argv)
    assert exit_info.value.code == 2
    err = capsys.readouterr().err
    assert err.startswith('Usage: staticlm schema [-h] {tokenize,train,eval,serve,result}\n')
    assert expected in err


def _entry(help_text: str, flag: str) -> str:
    """The entry of `flag` in the help: its line, and the line of its help when the flags fill the first."""
    lines = help_text.splitlines()
    [start] = [i for i, line in enumerate(lines) if line.startswith((f'  {flag} ', f'  {flag},'))]
    end = next(i for i in range(start + 1, len(lines)) if not lines[i].startswith(' ' * 10))
    return ' '.join(line.strip() for line in lines[start:end])


def test_the_help_shows_no_default_for_a_required_argument_or_a_no_flag(capsys: pytest.CaptureFixture[str]) -> None:
    train, evaluate = _run(['train', '--help'], capsys), _run(['eval', '--help'], capsys)

    for help_text, flag in [
        (train, '--static_model_name_or_path'),
        (evaluate, '--model_name_or_path'),
        (evaluate, '--output_file'),
        (evaluate, '--no_bf16'),
        (train, '--no_remove_unused_columns'),
    ]:
        assert '(default:' not in _entry(help_text, flag), flag
    assert _entry(evaluate, '--bf16').endswith('(default: True)')
    assert _entry(train, '--max_steps').endswith('(default: -1)')
    assert _entry(train, '--remove_unused_columns').endswith('(default: True)')


def test_staticlm_is_the_only_command() -> None:
    pyproject = tomllib.loads((REPO_ROOT / 'pyproject.toml').read_text())
    assert pyproject['project']['scripts'] == {'staticlm': 'staticlm.cli:main'}


def test_eval_takes_the_log_levels_of_transformers(capsys: pytest.CaptureFixture[str]) -> None:
    main(['schema', 'eval'])
    assert json.loads(capsys.readouterr().out)['properties']['log_level']['enum'] == list(trainer_log_levels)


def test_no_file_names_the_removed_commands() -> None:
    skipped = {'__pycache__', '_build', 'dist', 'outputs'}
    named = [
        path.relative_to(REPO_ROOT)
        for path in REPO_ROOT.rglob('*')
        if path.suffix in {'.md', '.py', '.yaml', '.yml', '.json', '.toml', '.txt', '.ini', '.sh', '.cfg'}
        # .github holds the workflows; other hidden directories are tools' state, or other worktrees.
        and not any(
            (part.startswith('.') and part != '.github') or part in skipped
            for part in path.relative_to(REPO_ROOT).parts
        )
        and re.search(r'staticlm-(train|eval)\b', path.read_text(errors='replace'))
    ]
    assert named == []


@pytest.mark.parametrize(('flags', 'logged'), [([], True), (['--log_level', 'warning'], False)])
def test_eval_logs_at_its_log_level(tmp_path: Path, flags: list[str], logged: bool) -> None:
    args, data = _lm_arguments(tmp_path)
    argv = [
        *('eval', '--model_name_or_path', args.model_name_or_path, '--validation_file', str(data.validation_file)),
        *('--output_file', args.output_file, '--max_eval_samples', '5', '--bootstrap_samples', '50', *flags),
    ]
    # A separate process: the command configures the root logger, which must not leak into other tests.
    code = f'from staticlm.cli import main; main({argv!r})'
    run = subprocess.run([sys.executable, '-c', code], check=True, capture_output=True, text=True)

    assert json.loads((tmp_path / 'eval.json').read_text())['num_blocks'] == 5
    assert (' - INFO - staticlm.cli.evaluate - {"ce": ' in run.stdout) is logged
