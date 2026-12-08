import importlib.util
import os
import re
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from safetensors.numpy import save_file

from staticlms.cli.arguments import ParsedArguments, parse_arguments
from tests.config_files import write_config
from tests.text_configs import small_gpt2_overrides
from tests.text_data import FIRST_WORD_ID, save_tokenizer, write_text

V, D = 40, 8
LINE = list(range(FIRST_WORD_ID, V))
"""Every line of the training text: all the words in order, which the tokenizer puts between [CLS] and [SEP]."""
Parse = Callable[..., ParsedArguments]


@pytest.fixture(autouse=True)
def plain_wide_help(monkeypatch: pytest.MonkeyPatch) -> None:
    """Help without colour, one line per argument at most, whatever the terminal of the test run."""
    monkeypatch.setenv('COLUMNS', '400')
    monkeypatch.delenv('FORCE_COLOR', raising=False)
    monkeypatch.setenv('NO_COLOR', '1')


@pytest.fixture
def train_config(tmp_path: Path) -> dict[str, Any]:
    """A tiny CPU run: a repeating token pattern the decoder can learn in a few dozen steps.

    The training text is 216 lines of `LINE`: 7,992 tokens with [CLS] and [SEP], 999 blocks of 8.
    """
    rng = np.random.default_rng(0)
    static_model = tmp_path / 'static_model'
    static_model.mkdir()
    save_file({'embeddings': rng.standard_normal((V, D)).astype(np.float32)}, static_model / 'model.safetensors')
    save_tokenizer(static_model, V)
    write_text(tmp_path / 'train.txt', [LINE] * 216)
    write_text(tmp_path / 'valid.txt', [LINE] * 5)
    return {
        'model_type': 'static_lm',
        'config_overrides': 'input_embedding=learned',
        'text_config_overrides': small_gpt2_overrides(n_embd=32, n_positions=8),
        'static_model_name_or_path': str(static_model),
        'train_file': str(tmp_path / 'train.txt'),
        'validation_file': str(tmp_path / 'valid.txt'),
        'output_dir': str(tmp_path / 'out'),
        'max_steps': 40,
        'per_device_train_batch_size': 16,
        'learning_rate': 3e-3,
        'warmup_steps': 4,
        'logging_steps': 5,
        'save_strategy': 'no',
        'report_to': 'none',
        'use_cpu': True,
        'seed': 0,
    }


@pytest.fixture
def parse(tmp_path: Path) -> Parse:
    """`parse(config, *flags, suffix='.yaml')`: write `config` to a config file of that suffix and parse it the way
    `staticlms train` does."""

    def parse(config: dict[str, Any], *flags: str, suffix: str = '.yaml') -> ParsedArguments:
        path = write_config(tmp_path / f'train{suffix}', config)
        return parse_arguments([str(path), *flags])

    return parse


def run_card_usage(directory: Path) -> int:
    """Run each Python example of the model card in `directory` in a new process, against that directory: the card's
    placeholder for the model id is replaced by its path. An example that needs a library that is not installed is
    skipped.

    Returns:
        The number of examples run.
    """
    from staticlms.model_card import PLACEHOLDER

    examples = re.findall(r'```python\n(.*?)```', (directory / 'README.md').read_text(), re.DOTALL)
    run = 0
    for example in examples:
        if 'sentence_transformers' in example and importlib.util.find_spec('sentence_transformers') is None:
            continue
        if "backend='onnx'" in example and importlib.util.find_spec('onnxruntime') is None:
            continue
        code = example.replace(PLACEHOLDER, str(directory))
        subprocess.run([sys.executable, '-c', code], check=True, env=os.environ | {'HF_HUB_OFFLINE': '1'})
        run += 1
    return run
