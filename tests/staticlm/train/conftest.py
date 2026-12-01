from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from safetensors.numpy import save_file

from staticlm.train.arguments import ParsedArguments, parse_arguments
from tests.staticlm.config_files import write_config
from tests.staticlm.text_data import FIRST_WORD_ID, save_tokenizer, write_text

V, D = 40, 8
LINE = list(range(FIRST_WORD_ID, V))
"""Every line of the training text: all the words in order, which the tokenizer puts between [CLS] and [SEP]."""
Parse = Callable[..., ParsedArguments]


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
        'model_type': 'rescan',
        'config_overrides': 'hidden_size=32,num_hidden_layers=1,max_position_embeddings=8,conditioning=residual',
        'static_model_name_or_path': str(static_model),
        'train_file': str(tmp_path / 'train.txt'),
        'validation_file': str(tmp_path / 'valid.txt'),
        'output_dir': str(tmp_path / 'out'),
        'max_steps': 40,
        'per_device_train_batch_size': 16,
        'learning_rate': 3e-3,
        'warmup_steps': 4,
        'custom_lr_scheduler': 'prelim_cosine',
        'decay_all_parameters': True,
        'logging_steps': 5,
        'save_strategy': 'no',
        'report_to': 'none',
        'use_cpu': True,
        'seed': 0,
    }


@pytest.fixture
def parse(tmp_path: Path) -> Parse:
    """`parse(config, *flags, suffix='.yaml')`: write `config` to a config file of that suffix and parse it the way
    `staticlm-train` does."""

    def parse(config: dict[str, Any], *flags: str, suffix: str = '.yaml') -> ParsedArguments:
        path = write_config(tmp_path / f'train{suffix}', config)
        return parse_arguments([str(path), *flags])

    return parse
