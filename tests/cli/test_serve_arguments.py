"""`staticlms serve`'s arguments, its help and its message without the serve extra, none of which need the extra."""

import dataclasses
import json
import sys
from pathlib import Path

import pytest

from staticlms.cli import SERVE_INSTALL, main
from staticlms.cli.arguments import ArgumentsError, ServeArguments, parse_serve_arguments
from tests.config_files import write_config


def test_the_help_shows_the_model_as_the_first_argument(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exit_info:
        main(['serve', '--help'])

    assert exit_info.value.code == 0
    out = capsys.readouterr().out
    assert out.startswith('Usage: staticlms serve [MODEL | CONFIG] [--flag value ...]\n')
    assert '--max_running_requests' in out
    assert 'no authentication' in ' '.join(out.split())


def test_the_model_comes_first_or_from_a_config_file(tmp_path: Path) -> None:
    config = write_config(tmp_path / 'serve.yaml', {'model_name_or_path': 'model', 'port': 9000})

    assert parse_serve_arguments(['model', '--backend', 'onnx', '--quantize', 'output']) == ServeArguments(
        model_name_or_path='model', backend='onnx', quantize='output'
    )
    assert parse_serve_arguments([str(config), '--port', '9001']) == ServeArguments(
        model_name_or_path='model', port=9001
    )
    assert parse_serve_arguments(['--model_name_or_path', 'model']).backend == 'torch'


@pytest.mark.parametrize(
    ('argv', 'problem'),
    [
        ([], 'model_name_or_path: Field required'),
        (['model', '--quantize', 'output'], "['quantize'] are not settings of backend torch, which takes none"),
        (['model', '--port', '70000'], 'port: Input should be less than or equal to 65535'),
        (['model', '--max_running_requests', '0'], 'max_running_requests: Input should be greater than or equal to 1'),
        (
            ['model', '--max_running_requests', '4', '--max_concurrent_requests', '2'],
            'max_concurrent_requests (2) must be at least max_running_requests (4)',
        ),
    ],
)
def test_a_wrong_argument_is_an_error_that_names_it(argv: list[str], problem: str) -> None:
    with pytest.raises(ArgumentsError) as error:
        parse_serve_arguments(argv)

    assert any(problem in line for line in error.value.problems), error.value.problems


@pytest.mark.parametrize(
    ('reference', 'problem'),
    [
        ('tests.text_processors.tag', 'preprocess must be module:function, such as'),
        ('no_such_module:tag', "preprocess: no module named 'no_such_module'; put the directory that holds it on "),
        ('tests.text_processors:missing', "preprocess: tests.text_processors has nothing named 'missing', not a"),
        ('tests.text_processors:NOT_A_FUNCTION', "preprocess: tests.text_processors has int named 'NOT_A_FUNCTION'"),
        (
            'tests.text_processors_broken:f',
            (
                'preprocess: importing tests.text_processors_broken failed: ModuleNotFoundError: No module named '
                "'a_package_that_is_not_installed'"
            ),
        ),
    ],
)
def test_a_text_processor_that_does_not_import_is_an_error_that_says_what_to_fix(reference: str, problem: str) -> None:
    with pytest.raises(ArgumentsError) as error:
        parse_serve_arguments(['model', '--preprocess', reference])

    assert any(problem in line for line in error.value.problems), error.value.problems


def test_text_processors_are_imported_by_name_from_flags_or_a_config_file(tmp_path: Path) -> None:
    from tests import text_processors

    config = write_config(
        tmp_path / 'serve.yaml', {'model_name_or_path': 'model', 'postprocess': 'tests.text_processors:tag'}
    )

    args = parse_serve_arguments([str(config), '--preprocess', 'tests.text_processors:add_a_word'])

    assert args.text_processors() == {'preprocess': text_processors.add_a_word, 'postprocess': text_processors.tag}
    assert parse_serve_arguments(['model']).text_processors() == {}


def test_without_the_extra_the_command_says_how_to_install_it(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setitem(sys.modules, 'fastapi', None)
    monkeypatch.delitem(sys.modules, 'staticlms.cli.serve', raising=False)

    with pytest.raises(SystemExit) as exit_info:
        main(['serve', 'model'])

    assert exit_info.value.code == f'error: {SERVE_INSTALL}'
    assert SERVE_INSTALL == "staticlms serve needs FastAPI and Uvicorn: pip install 'staticlms[serve]'"


def test_the_schema_of_a_config_file_lists_every_argument(capsys: pytest.CaptureFixture[str]) -> None:
    main(['schema', 'serve'])

    schema = json.loads(capsys.readouterr().out)
    assert schema['properties'].keys() == {field.name for field in dataclasses.fields(ServeArguments)}
    assert all(field.get('description') for field in schema['properties'].values())
