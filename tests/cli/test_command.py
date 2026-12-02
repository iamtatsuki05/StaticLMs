"""The `staticlm` command: `staticlm train`, `staticlm eval` and `staticlm schema`."""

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

from staticlm.cli import main
from staticlm.cli.arguments import EVAL_GROUPS, TRAIN_GROUPS
from staticlm.evaluation import EvaluationResult
from tests.cli.test_evaluate import _lm_arguments
from tests.slow_parquet import REPO_ROOT

GROUPS = {'train': TRAIN_GROUPS, 'eval': EVAL_GROUPS}


@pytest.fixture(autouse=True)
def plain_wide_help(monkeypatch: pytest.MonkeyPatch) -> None:
    """Help without colour, one line per argument at most, whatever the terminal of the test run."""
    monkeypatch.setenv('COLUMNS', '400')
    monkeypatch.delenv('FORCE_COLOR', raising=False)
    monkeypatch.setenv('NO_COLOR', '1')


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
    assert _run(['schema', '--help'], capsys).startswith('Usage: staticlm schema [-h] {train,eval,result}\n')
    out = _run(['--help'], capsys)
    assert out.startswith('Usage: staticlm [-h] COMMAND ...\n')
    assert re.findall(r'^ {4}(\S+)', out, re.MULTILINE) == ['train', 'eval', 'schema']


def _schema(of: str, capsys: pytest.CaptureFixture[str]) -> dict[str, Any]:
    main(['schema', of])
    schema: dict[str, Any] = json.loads(capsys.readouterr().out)
    return schema


def _description(cls: type[Any], field: dataclasses.Field[Any]) -> str:
    info = getattr(cls, '__pydantic_fields__', {}).get(field.name)
    return info.description if info is not None else field.metadata['help'].replace('%%', '%')


@pytest.mark.parametrize('command', ['train', 'eval'])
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
    configs = sorted((REPO_ROOT / 'config' / command).glob('*.yaml'))
    assert configs
    for config in configs:
        assert not list(validator.iter_errors(yaml.safe_load(config.read_text()))), config
    assert not validator.is_valid({'learnig_rate': 0.001})
    # Flags can give what a file leaves out, as --model_name_or_path to config/eval/lm.yaml.
    assert validator.is_valid({})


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


def test_a_flag_before_the_command_is_an_error(capsys: pytest.CaptureFixture[str]) -> None:
    # Handed on, it would land ahead of the config file, which then would not be read as one.
    with pytest.raises(SystemExit) as exit_info:
        main(['--do_train', 'train', 'train.yaml'])
    assert exit_info.value.code == 2
    assert 'unrecognized arguments: --do_train' in capsys.readouterr().err


def test_staticlm_is_the_only_command() -> None:
    pyproject = tomllib.loads((REPO_ROOT / 'pyproject.toml').read_text())
    assert pyproject['project']['scripts'] == {'staticlm': 'staticlm.cli:main'}


def test_no_file_names_the_removed_commands_but_the_changelog() -> None:
    skipped = {'__pycache__', '_build', 'api', 'dist', 'outputs'}
    named = [
        path.relative_to(REPO_ROOT)
        for path in REPO_ROOT.rglob('*')
        if path.suffix in {'.md', '.py', '.yaml', '.yml', '.json', '.toml', '.txt', '.ini', '.sh', '.cfg'}
        and not any(part.startswith('.') or part in skipped for part in path.relative_to(REPO_ROOT).parts)
        and path.name != 'CHANGELOG.md'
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
