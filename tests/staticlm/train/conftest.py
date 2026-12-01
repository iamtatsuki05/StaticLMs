from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml
from safetensors.numpy import save_file
from transformers import BertTokenizer

from staticlm.train.arguments import ParsedArguments, parse_arguments

V, D = 40, 8
Parse = Callable[..., ParsedArguments]


@pytest.fixture
def train_config(tmp_path: Path) -> dict[str, Any]:
    """A tiny CPU run: a repeating token pattern the decoder can learn in a few dozen steps."""
    rng = np.random.default_rng(0)
    static_model = tmp_path / 'static_model'
    static_model.mkdir()
    save_file({'embeddings': rng.standard_normal((V, D)).astype(np.float32)}, static_model / 'model.safetensors')
    vocab = ['[PAD]', '[UNK]', '[CLS]', '[SEP]', '[MASK]'] + [f'w{i}' for i in range(V - 5)]
    BertTokenizer(vocab={token: i for i, token in enumerate(vocab)}).save_pretrained(static_model)
    np.tile(np.arange(V, dtype=np.uint16), 200).tofile(tmp_path / 'train.bin')
    np.tile(np.arange(V, dtype=np.uint16), 5).tofile(tmp_path / 'valid.bin')
    return {
        'model_type': 'rescan',
        'config_overrides': 'hidden_size=32,num_hidden_layers=1,max_position_embeddings=8,conditioning=residual',
        'static_model_name_or_path': str(static_model),
        'train_file': str(tmp_path / 'train.bin'),
        'validation_file': str(tmp_path / 'valid.bin'),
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
    """`parse(config, *flags)`: write `config` to a YAML file and parse it the way `staticlm-train` does."""

    def parse(config: dict[str, Any], *flags: str) -> ParsedArguments:
        path = tmp_path / 'train.yaml'
        path.write_text(yaml.safe_dump(config))
        return parse_arguments([str(path), *flags])

    return parse
