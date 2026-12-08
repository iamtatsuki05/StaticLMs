from collections.abc import Iterator
from pathlib import Path
from typing import Any

import datasets
import numpy as np
import pytest
from safetensors.numpy import save_file

from staticlms.cli.arguments import ParsedArguments
from staticlms.models.static_lm.modeling_static_lm import INPUT_EMBEDDINGS
from staticlms_research.train import parse_arguments
from tests.cli.conftest import Parse, plain_wide_help  # noqa: F401 (autouse: the help of the entry points)
from tests.config_files import write_config
from tests.text_data import FIRST_WORD_ID, save_tokenizer, write_text

V, D = 40, 8
LINE = list(range(FIRST_WORD_ID, V))


@pytest.fixture(autouse=True)
def datasets_cache(tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Keep the Arrow files the tests write out of the user's datasets cache, also in the processes they start.

    A copy of the fixture of tests/conftest.py, which does not apply to research/tests.
    """
    cache = tmp_path_factory.mktemp('datasets_cache')
    monkeypatch.setattr(datasets.config, 'HF_DATASETS_CACHE', cache)
    monkeypatch.setenv('HF_DATASETS_CACHE', str(cache))
    return cache


@pytest.fixture(autouse=True)
def restore_input_embeddings() -> Iterator[None]:
    """Restore `INPUT_EMBEDDINGS` after tests whose entry points call `input_variants.register()`."""
    saved = dict(INPUT_EMBEDDINGS)
    yield
    INPUT_EMBEDDINGS.clear()
    INPUT_EMBEDDINGS.update(saved)


@pytest.fixture(autouse=True)
def no_waiting_for_absent_run_directories(monkeypatch: pytest.MonkeyPatch) -> None:
    """A new run's directory is absent; the tests need not look for it again for 20 s."""
    import staticlms_research.train

    monkeypatch.setattr(staticlms_research.train, 'ABSENT_WAIT', 0.0)


@pytest.fixture
def train_config(tmp_path: Path) -> dict[str, Any]:
    """A tiny CPU run of a ReScan decoder: a repeating token pattern it can learn in a few dozen steps.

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
    `python -m staticlms_research.train` does."""

    def parse(config: dict[str, Any], *flags: str, suffix: str = '.yaml') -> ParsedArguments:
        path = write_config(tmp_path / f'train{suffix}', config)
        return parse_arguments([str(path), *flags])

    return parse
