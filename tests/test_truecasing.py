"""`staticlm.truecasing.restore_case`. All but the tests of a missing package need the truecase extra; none needs the
network: the model comes with the package."""

import importlib
import sys
import threading
from pathlib import Path
from types import ModuleType

import pytest

from staticlm.cli.arguments import ArgumentsError, parse_serve_arguments


def _truecasing() -> ModuleType:
    pytest.importorskip('truecase', reason='needs the truecase extra: uv sync --extra truecase')
    return importlib.import_module('staticlm.truecasing')


@pytest.mark.parametrize(
    ('prompt', 'completion', 'expected'),
    [
        # A prompt that ends a sentence, or none: the completion starts one.
        ('It rained.', ' the city of new york was quiet.', ' The city of New York was quiet.'),
        ('', 'the usa is large.', 'The USA is large.'),
        # An acronym that starts a sentence keeps its capitals.
        ('', 'usa is large.', 'USA is large.'),
        # A prompt that runs on: its first word stays lower; each later sentence starts on its own.
        ('It was', ' raining hard. the city was quiet.', ' raining hard. The city was quiet.'),
        ('', 'the cat sat. the usa is large.', 'The cat sat. The USA is large.'),
        # A full stop between numbers, as WordPiece decodes 2.0, does not end a sentence.
        ('', 'version 2. 0 of the code is out.', 'Version 2. 0 of the code is out.'),
        # A prompt that runs on: the first word is not a sentence start, but a later one is.
        ('The history of', ' new york is long. i think so.', ' New York is long. I think so.'),
        ('We went to', ' paris and london', ' Paris and London'),
        # WordPiece's spacing and the stripped accents stay; only the case changes.
        ('', "it ' s in zurich , isn ' t it ?", "It ' s in Zurich , isn ' t it ?"),
    ],
)
def test_capital_letters_come_back_and_nothing_else_changes(prompt: str, completion: str, expected: str) -> None:
    restore_case = _truecasing().restore_case

    restored = restore_case(prompt, completion)

    assert restored == expected
    assert restored.lower() == completion.lower()


def test_concurrent_calls_give_the_answers_of_serial_ones() -> None:
    """The server calls a postprocess from several threads at once, on one loaded model."""
    restore_case = _truecasing().restore_case
    inputs = [('', f'the usa and new york, number {i}. i went to paris on monday.') for i in range(64)]
    inputs += [('It was', f' in london {i} times, said john smith.') for i in range(64)]
    serial = [restore_case(*pair) for pair in inputs]
    results: list[str | None] = [None] * len(inputs)
    barrier = threading.Barrier(8)

    def work(worker: int) -> None:
        barrier.wait()
        for _ in range(5):
            for i in range(worker, len(inputs), 8):
                results[i] = restore_case(*inputs[i])

    threads = [threading.Thread(target=work, args=(worker,)) for worker in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert results == serial


def test_it_is_a_postprocess_of_the_text_generator_and_the_server(tmp_path: Path) -> None:
    truecasing = _truecasing()
    from staticlm import StaticLMTextGenerator
    from tests.backend.models import V, save_model
    from tests.text_data import save_tokenizer

    save_model(tmp_path)
    save_tokenizer(tmp_path, V)
    plain = StaticLMTextGenerator.from_pretrained(str(tmp_path))
    cased = StaticLMTextGenerator.from_pretrained(str(tmp_path), postprocess=truecasing.restore_case)

    for prompt in ('w1 w2.', 'w1 w2'):
        expected = truecasing.restore_case(prompt, plain(prompt, max_new_tokens=8)[0])
        assert cased(prompt, max_new_tokens=8) == [expected]
    args = parse_serve_arguments(['model', '--postprocess', 'staticlm.truecasing:restore_case'])
    assert args.text_processors() == {'postprocess': truecasing.restore_case}


def test_without_the_package_the_error_says_what_to_install(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, 'truecase', None)
    monkeypatch.delitem(sys.modules, 'staticlm.truecasing', raising=False)

    with pytest.raises(ImportError, match=r"pip install 'staticlm\[truecase\]'"):
        importlib.import_module('staticlm.truecasing')
    # The server stops when it reads its arguments, naming the argument.
    with pytest.raises(ArgumentsError) as error:
        parse_serve_arguments(['model', '--postprocess', 'staticlm.truecasing:restore_case'])
    assert any(
        'postprocess: importing staticlm.truecasing failed: ImportError: staticlm.truecasing needs the truecase '
        "package: pip install 'staticlm[truecase]'" in problem
        for problem in error.value.problems
    ), error.value.problems


def test_without_the_model_file_the_error_says_how_to_get_it_back(monkeypatch: pytest.MonkeyPatch) -> None:
    truecase = pytest.importorskip('truecase', reason='needs the truecase extra: uv sync --extra truecase')

    def missing(*args: object) -> None:
        raise FileNotFoundError(2, 'No such file or directory', 'truecase/data/english.dist')

    monkeypatch.setattr(truecase, 'TrueCaser', missing)
    monkeypatch.delitem(sys.modules, 'staticlm.truecasing', raising=False)

    with pytest.raises(FileNotFoundError, match=r'no model file \(truecase/data/english.dist\); reinstall it'):
        importlib.import_module('staticlm.truecasing')
