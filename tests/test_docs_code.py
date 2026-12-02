"""The code in the docs runs, and the Japanese pages carry the code of the English ones.

Each English page's Python blocks run in order as one script, as a reader runs them, in a new process in a temporary
directory, offline, on a tiny local model2vec model in place of the Hub model they name. The paths a page reads as the output of
an earlier training run (`outputs/lm_baseline`, ...) hold untrained models of the same kind, written by `STAND_INS`.
Every `staticlm train` and `staticlm eval` line of a shell block goes through the command's own argument parsing,
config file included, without training; `staticlm schema` lines print their schema. A block or line that cannot run
here is listed in `SKIPPED`, with the reason, and shows in the report as a skip.
"""

import ast
import json
import os
import re
import shlex
import subprocess
import sys
import textwrap
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
from safetensors.numpy import save_file

from staticlm.cli import main
from staticlm.cli.arguments import parse_arguments, parse_eval_arguments
from tests.text_data import save_tokenizer

DOCS = Path(__file__).resolve().parents[1] / 'docs'
REPOSITORY = DOCS.parent
PAGES = sorted(path.relative_to(DOCS / 'en').as_posix() for path in (DOCS / 'en').rglob('*.md'))
HUB_MODEL = 'minishlab/potion-base-8M'
# A fence may be indented, as in a list item; its code is indented as much.
FENCE = re.compile(r'^([ \t]*)(`{3,})([^\s`]*)[^\n]*\n(.*?)^\1\2[ \t]*$', re.MULTILINE | re.DOTALL)
CODE = ('python', 'bash', 'yaml', 'json', 'toml')
"""The languages of code blocks; a block without one holds a diagram or a sketch in words, which the Japanese
pages translate."""

SKIPPED = {
    ('quickstart.md', 'staticlm train path/to/train.yaml'): 'a placeholder for the reader’s own config file',
    ('guides/configuration.md', 'staticlm train [CONFIG] [--flag value ...]'): 'the syntax of the command',
    ('guides/distributed.md', '--deepspeed examples/config/train/ds_config/ds_zero1.json'): (
        'needs DeepSpeed (Linux with CUDA), without which the flag is an error by design'
    ),
    ('guides/training.md', 'build_trainer(parse_arguments('): 'downloads WikiText-103 and trains for 1,000 steps',
    ('guides/training.md', 'load_raw_dataset(data_args'): 'downloads the validation split of WikiText-103',
    ('guides/extending.md', "INPUT_EMBEDDINGS['mine']"): 'MyInput stands for a module of the reader',
    ('guides/extending.md', "OUTPUT_EMBEDDINGS['scaled']"): 'ScaledOutput stands for a module of the reader',
    ('guides/extending.md', "GENERATION_BACKENDS['openvino']"): 'OpenVINOBackend stands for a class of the reader',
    ('conceptual/architecture.md', 'StaticLMConfig.from_dict(static.config'): (
        'a fragment: `static` is a trained model the text describes'
    ),
}
"""(page, a text that occurs in exactly one of its blocks or command lines) to why it does not run here."""

NEEDS = {'guides/generation.md': ('onnx', 'onnxruntime', 'onnxscript')}
"""Packages a page's Python blocks need beyond the dev group, by page: without them the page skips."""


def blocks(page: Path) -> list[tuple[str, str]]:
    """The fenced code blocks of `page` in one of the languages `CODE`, as (language, code), in order."""
    return [(m[3], textwrap.dedent(m[4])) for m in FENCE.finditer(page.read_text()) if m[3] in CODE]


def skip_reason(page: str, code: str) -> str | None:
    return next((reason for (where, text), reason in SKIPPED.items() if where == page and text in code), None)


def without_comments(language: str, code: str) -> str:
    """The code a reader runs: the Japanese pages translate the comments."""
    if language == 'python':
        return ast.dump(ast.parse(code))
    lines = (re.sub(r'(^|\s)#.*$', '', line).rstrip() for line in code.splitlines())
    return '\n'.join(line for line in lines if line)


def command_lines(code: str) -> list[list[str]]:
    """The `staticlm ...` commands of a shell block, as argv after `staticlm`, also when a launcher runs them."""
    commands = []
    for line in code.replace('\\\n', ' ').splitlines():
        words = shlex.split(line, comments=True)
        if words and (words[0] == 'staticlm' or words[0] in ('torchrun', 'accelerate')) and 'staticlm' in words:
            commands.append(words[words.index('staticlm') + 1 :])
    return commands


def tiny_static_model(directory: Path) -> None:
    """A model2vec model of 40 random rows of width 8 with a word-level tokenizer, the stand-in for HUB_MODEL."""
    directory.mkdir(parents=True)
    rows = np.random.default_rng(0).standard_normal((40, 8)).astype(np.float32)
    save_file({'embeddings': rows}, directory / 'model.safetensors')
    save_tokenizer(directory, 40)


def causal_model(static_model: Path, directory: Path) -> None:
    from transformers import AutoTokenizer

    from staticlm import StaticLMForCausalLM

    StaticLMForCausalLM.from_model2vec(str(static_model)).save_pretrained(directory)
    AutoTokenizer.from_pretrained(static_model).save_pretrained(directory)


def masked_model(static_model: Path, directory: Path) -> None:
    from transformers import AutoTokenizer

    from staticlm import StaticLMForMaskedLM

    bert = {
        'model_type': 'bert',
        'hidden_size': 32,
        'num_hidden_layers': 1,
        'num_attention_heads': 4,
        'intermediate_size': 64,
        'vocab_size': 1,
        'hidden_dropout_prob': 0.0,
        'attention_probs_dropout_prob': 0.0,
    }
    StaticLMForMaskedLM.from_model2vec(str(static_model), text_config=bert).save_pretrained(directory)
    AutoTokenizer.from_pretrained(static_model).save_pretrained(directory)


def exported_causal_model(static_model: Path, directory: Path) -> None:
    from staticlm import export_onnx_model

    causal_model(static_model, directory)
    export_onnx_model(str(directory))  # the page loads the onnx backend before it shows the export


STAND_INS: dict[str, dict[str, Callable[[Path, Path], None]]] = {
    'quickstart.md': {'outputs/lm_baseline': causal_model},
    'guides/training.md': {'outputs/lm_baseline': causal_model, 'outputs/mlm_static': masked_model},
    'guides/generation.md': {'path/to/model': exported_causal_model},
}
"""Per page, the paths it reads as the output of a training run, and what writes a model there."""


@pytest.mark.parametrize('page', PAGES)
def test_the_japanese_page_has_the_code_of_the_english_one(page: str) -> None:
    if not (DOCS / 'ja' / page).exists():
        pytest.skip('the Japanese site links to the English API pages')
    english, japanese = blocks(DOCS / 'en' / page), blocks(DOCS / 'ja' / page)

    assert [(language, without_comments(language, code)) for language, code in japanese] == [
        (language, without_comments(language, code)) for language, code in english
    ]


@pytest.mark.parametrize('page', PAGES)
def test_the_python_blocks_run(page: str, tmp_path: Path) -> None:
    python = [code for language, code in blocks(DOCS / 'en' / page) if language == 'python']
    runnable = [code for code in python if skip_reason(page, code) is None]
    if not runnable:
        pytest.skip('every Python block is in SKIPPED' if python else 'no Python block')
    for module in NEEDS.get(page, ()):
        pytest.importorskip(module, reason=f'{page} needs {module}: uv sync --extra onnx')
    static_model = tmp_path / 'static_model'
    tiny_static_model(static_model)
    for path, write in STAND_INS.get(page, {}).items():
        write(static_model, tmp_path / path)

    # One script of the page's blocks, run in a new process: the blocks share their names, as on the page, and what
    # they register or import stays out of the test process.
    script = tmp_path / 'page.py'
    script.write_text('\n'.join(code.replace(repr(HUB_MODEL), repr(str(static_model))) for code in runnable))
    env = os.environ | {'HF_HUB_OFFLINE': '1', 'HF_DATASETS_OFFLINE': '1'}
    command = [sys.executable, str(script)]
    run = subprocess.run(command, check=False, cwd=tmp_path, env=env, capture_output=True, text=True)

    assert run.returncode == 0, f'{page}:\n{run.stderr[-3000:]}'


COMMANDS = [
    (page, argv)
    for page in PAGES
    for language, code in blocks(DOCS / 'en' / page)
    if language == 'bash'
    for argv in command_lines(code)
]


@pytest.mark.parametrize(('page', 'argv'), COMMANDS, ids=[f'{page}: {" ".join(argv)}' for page, argv in COMMANDS])
def test_the_staticlm_command_lines_parse(
    page: str, argv: list[str], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    reason = skip_reason(page, ' '.join(['staticlm', *argv]))
    if reason is not None:
        pytest.skip(reason)
    monkeypatch.chdir(REPOSITORY)  # the commands name examples/config/... from the repository root
    command, args = argv[0], argv[1 : argv.index('>') if '>' in argv else None]
    if command == 'train':
        # The shipped configs train in bf16 on a GPU, which TrainingArguments refuses on a machine without one, such
        # as CI's; these flags come after the page's, as tests/test_configs.py passes them.
        parse_arguments([*args, '--bf16', 'false', '--use_cpu', 'true'])
    elif command == 'eval':
        parse_eval_arguments(args)
    else:
        main([command, *args])
        assert json.loads(capsys.readouterr().out)['type'] == 'object'


@pytest.mark.parametrize(('page', 'text'), list(SKIPPED), ids=[f'{page}: {text}' for page, text in SKIPPED])
def test_skipped(page: str, text: str) -> None:
    """Report each skipped block or line with its reason, after checking that it still names exactly one: a skip
    that matches nothing, or two blocks, would hide a block that changed."""
    found = [code for _, code in blocks(DOCS / 'en' / page) if text in code.replace('\\\n', ' ')]
    assert len(found) == 1, f'{text!r} is in {len(found)} blocks of {page}'
    pytest.skip(SKIPPED[page, text])
