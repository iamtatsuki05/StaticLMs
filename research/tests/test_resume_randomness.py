"""A run that draws random numbers while it trains, stopped by the time limit or killed between checkpoints and then
resumed, ends at the weights of an unbroken run, to the last bit on the CPU: one test per kind of randomness the
experiments train with (ordinary causal training on stored blocks is `test_time_limit.py`)."""

import json
from collections.abc import Callable, Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from safetensors.torch import load_file

import staticlms_research.train as module
from staticlms.trainer import MASKS_BY_STEP
from staticlms_research.train import INCOMPLETE, train
from staticlms_research.trainer import ResearchTrainer
from tests.backend.models import BODIES
from tests.cli.conftest import Parse, V
from tests.text_configs import small_gpt2_overrides
from tests.text_data import FIRST_WORD_ID, write_text

ROOT = Path(__file__).parents[2]


def _random_lines(tmp_path: Path, config: dict[str, Any]) -> dict[str, Any]:
    rng = np.random.default_rng(1)
    write_text(tmp_path / 'train.txt', [rng.integers(FIRST_WORD_ID, V, size=rng.integers(5, 30)) for _ in range(400)])
    return config


def _sources(tmp_path: Path, config: dict[str, Any]) -> dict[str, Any]:
    rng = np.random.default_rng(2)
    texts = [' '.join(f'w{i - FIRST_WORD_ID}' for i in rng.integers(FIRST_WORD_ID, V, 9)) for _ in range(1500)]
    pq.write_table(pa.table({'text': texts}), tmp_path / 'web.parquet')
    del config['train_file']
    return config | {
        'train_sources': [f'web={tmp_path / "web.parquet"}'],
        'source_workers': 1,
        'max_train_samples': config['max_steps'] * config['per_device_train_batch_size'],
        'dataloader_num_workers': 0,
    }


def _encoder(tmp_path: Path, config: dict[str, Any]) -> dict[str, Any]:
    """The masked language model of paper 2 (`--mlm`, eurobert body), shrunk."""
    for key in ('model_type', 'config_overrides'):
        config.pop(key)
    return config | {
        'config_name': str(ROOT / 'research/config/model/mlm_eurobert.json'),
        'text_config_overrides': 'hidden_size=16,num_hidden_layers=1,num_attention_heads=2,num_key_value_heads=2,'
        'intermediate_size=32,max_position_embeddings=16',
        'block_size': 16,
        'mlm': True,
    }


def _llama(tmp_path: Path, config: dict[str, Any]) -> dict[str, Any]:
    config.pop('config_overrides')
    path = tmp_path / 'llama.json'
    text = BODIES['llama'] | {'num_hidden_layers': 1, 'max_position_embeddings': 16}
    path.write_text(json.dumps({'model_type': 'static_lm', 'input_embedding': 'static_small', 'text_config': text}))
    return config | {'model_type': 'static_lm', 'config_name': str(path), 'block_size': 16}


def _dropout(tmp_path: Path, config: dict[str, Any]) -> dict[str, Any]:
    config.pop('config_overrides')
    return config | {
        'model_type': 'static_lm',
        'config_overrides': 'input_embedding=learned',
        'text_config_overrides': small_gpt2_overrides(n_embd=32, n_positions=8, resid_pdrop=0.3, embd_pdrop=0.3),
    }


MODES: dict[str, Callable[[Path, dict[str, Any]], dict[str, Any]]] = {
    # Paper 2: the collator draws the masks, in the training process or in data-loader workers.
    'masked LM': lambda tmp, c: _encoder(tmp, _random_lines(tmp, c)),
    'masked LM, 2 workers': lambda tmp, c: _encoder(tmp, _random_lines(tmp, c)) | {'dataloader_num_workers': 2},
    'masked LM, streamed': lambda tmp, c: _encoder(tmp, _sources(tmp, c)),
    # Two micro-batches a step, each with masks of its own, and evaluations between the steps.
    'masked LM, accumulation': lambda tmp, c: (
        _encoder(tmp, _random_lines(tmp, c))
        | {
            'gradient_accumulation_steps': 2,
            'per_device_train_batch_size': 8,
            'eval_strategy': 'steps',
            'eval_steps': 4,
        }
    ),
    # Paper 1's objective ablation: the trainer masks the inputs (MEAP).
    'input masking': lambda tmp, c: _random_lines(tmp, c) | {'input_mask_rate': 0.5},
    # Paper 3: the trainer draws block-diffusion masks.
    'block diffusion': lambda tmp, c: _llama(tmp, _random_lines(tmp, c)) | {'block_diffusion_size': 4},
    # Draws from the global generators in the forward; on streamed sources, whose resume skips no data.
    'dropout, streamed': lambda tmp, c: _dropout(tmp, _sources(tmp, c)),
}


def _stop_by_time_limit(config: dict[str, Any], parse: Parse, monkeypatch: pytest.MonkeyPatch) -> None:
    # The time limit's clock ticks one second each time it is read: 2.5 s pass at the third logging step, 12.
    ticks: Iterator[int] = iter(range(10**6))
    monkeypatch.setattr(module, 'time', SimpleNamespace(monotonic=lambda: float(next(ticks)), sleep=lambda s: None))
    train(parse(config | {'max_train_hours': 2.5 / 3600}))
    assert (Path(config['output_dir']) / INCOMPLETE).read_text() == '12\n'


def _kill_between_checkpoints(config: dict[str, Any], parse: Parse, monkeypatch: pytest.MonkeyPatch) -> None:
    training_step = ResearchTrainer.training_step

    def killed_at_18(self: ResearchTrainer, *args: Any, **kwargs: Any) -> torch.Tensor:
        if self.state.global_step == 18:
            raise KeyboardInterrupt('killed')
        return training_step(self, *args, **kwargs)

    monkeypatch.setattr(ResearchTrainer, 'training_step', killed_at_18)
    with pytest.raises(KeyboardInterrupt):
        train(parse(config | {'max_train_hours': 1.0}))
    monkeypatch.setattr(ResearchTrainer, 'training_step', training_step)
    assert (Path(config['output_dir']) / 'checkpoint-16').is_dir()


STOPS = {'time limit': _stop_by_time_limit, 'kill': _kill_between_checkpoints}


@pytest.mark.parametrize('stop', STOPS)
@pytest.mark.parametrize('mode', MODES)
def test_a_resumed_run_draws_what_an_unbroken_run_draws(
    mode: str, stop: str, train_config: dict[str, Any], parse: Parse, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = {key: value for key, value in train_config.items() if key != 'custom_lr_scheduler'}
    config = MODES[mode](tmp_path, config | {'max_steps': 24, 'logging_steps': 4, 'lr_scheduler_type': 'cosine'})
    unbroken = train(parse(config | {'output_dir': str(tmp_path / 'unbroken')}))

    config |= {'output_dir': str(tmp_path / 'broken'), 'save_strategy': 'steps', 'save_steps': 8}
    STOPS[stop](config, parse, monkeypatch)
    resumed = train(parse(config | {'max_train_hours': 1.0}))

    expected, got = load_file(unbroken / 'model.safetensors'), load_file(resumed / 'model.safetensors')
    assert expected.keys() == got.keys()
    assert max(float((got[name] - expected[name]).abs().max()) for name in expected) == 0


def test_an_input_masking_run_of_older_code_is_not_resumed(
    train_config: dict[str, Any], parse: Parse, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = {key: value for key, value in train_config.items() if key != 'custom_lr_scheduler'}
    config = MODES['input masking'](tmp_path, config | {'max_steps': 24, 'logging_steps': 4})
    _stop_by_time_limit(config, parse, monkeypatch)
    # Its checkpoint as staticlms wrote it before the masks were drawn from a generator seeded by the step.
    (Path(config['output_dir']) / 'checkpoint-12' / MASKS_BY_STEP).unlink()

    with pytest.raises(ValueError, match='written by an older staticlms'):
        train(parse(config | {'max_train_hours': 1.0}))
