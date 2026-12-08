"""`staticlms tokenize`, and `staticlms train` and `staticlms eval` on its token block directories."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from staticlms.cli import main
from staticlms.cli.arguments import parse_eval_arguments
from staticlms.cli.evaluate import evaluate
from staticlms.cli.train import build_trainer
from staticlms.trainer import StaticLMTrainer
from tests.cli.conftest import Parse, V
from tests.text_configs import small_gpt2_overrides
from tests.text_data import FIRST_WORD_ID, write_text

TIMES = ('_runtime', '_per_second', '_per_step', 'data_wait_share')
"""Endings of the logged values that time the run."""


def _random_text(path: Path, lines: int, seed: int) -> str:
    rng = np.random.default_rng(seed)
    write_text(path, [rng.integers(FIRST_WORD_ID, V, rng.integers(1, 12)).tolist() for _ in range(lines)])
    return str(path)


@pytest.fixture
def token_blocks(train_config: dict[str, Any], tmp_path: Path) -> dict[str, Any]:
    """`train_config` on random text of 1,200 lines (more than a batch of 1,000 texts), and the same text written by
    `staticlms tokenize` to the token block directories `train` and `validation` under `tmp_path / 'blocks'`.

    Returns:
        The config of the run on the text.
    """
    train_config['train_file'] = _random_text(tmp_path / 'train.txt', 1200, seed=0)
    train_config['validation_file'] = _random_text(tmp_path / 'valid.txt', 100, seed=1)
    for split, text in (('train', train_config['train_file']), ('validation', train_config['validation_file'])):
        main(
            [
                'tokenize',
                '--text_file',
                text,
                '--static_model_name_or_path',
                train_config['static_model_name_or_path'],
                '--block_size',
                '8',
                '--output_dir',
                str(tmp_path / 'blocks' / split),
                '--cache_dir',
                str(tmp_path / 'cache'),
            ]
        )
    return train_config | {
        'max_steps': 6,
        'per_device_train_batch_size': 4,
        'logging_steps': 1,
        'eval_strategy': 'steps',
        'eval_steps': 3,
        'max_eval_samples': 16,
    }


def _on_blocks(config: dict[str, Any], tmp_path: Path) -> dict[str, Any]:
    del config['train_file'], config['validation_file']
    return config | {
        'train_blocks': [str(tmp_path / 'blocks' / 'train')],
        'validation_blocks': [str(tmp_path / 'blocks' / 'validation')],
    }


def _trained(config: dict[str, Any], parse: Parse, output_dir: Path) -> StaticLMTrainer:
    trainer = build_trainer(parse(config | {'output_dir': str(output_dir)}))
    trainer.train()
    return trainer


def test_training_on_token_blocks_is_training_on_the_text(
    token_blocks: dict[str, Any], parse: Parse, tmp_path: Path
) -> None:
    on_blocks = _on_blocks(dict(token_blocks), tmp_path)
    batches = [list(build_trainer(parse(config)).get_train_dataloader()) for config in (token_blocks, on_blocks)]
    assert len(batches[0]) > 1
    for text_batch, block_batch in zip(*batches, strict=True):
        assert text_batch.keys() == block_batch.keys() == {'input_ids', 'labels'}
        for name in text_batch:
            assert text_batch[name].dtype == block_batch[name].dtype == torch.long
            assert torch.equal(text_batch[name], block_batch[name])

    text = _trained(token_blocks, parse, tmp_path / 'text')
    blocks = _trained(on_blocks, parse, tmp_path / 'on_blocks')

    def logs(trainer: StaticLMTrainer) -> list[dict[str, float]]:
        return [{k: v for k, v in log.items() if not k.endswith(TIMES)} for log in trainer.state.log_history]

    assert logs(text) == logs(blocks)
    assert sum('eval_loss' in log for log in logs(text)) == 2
    assert text.model is not None and blocks.model is not None
    weights, other = text.model.state_dict(), blocks.model.state_dict()
    assert weights.keys() == other.keys()
    assert all(torch.equal(weights[name], other[name]) for name in weights)


def test_eval_on_token_blocks_scores_the_blocks_of_the_text(
    token_blocks: dict[str, Any], parse: Parse, tmp_path: Path
) -> None:
    model = tmp_path / 'model'
    trainer = _trained(token_blocks | {'max_steps': 2, 'eval_strategy': 'no'}, parse, model)
    trainer.save_model()
    common = ['--model_name_or_path', str(model), '--bootstrap_samples', '10', '--per_device_eval_batch_size', '8']

    on_text = evaluate(
        *parse_eval_arguments(
            [
                *common,
                '--output_file',
                str(tmp_path / 'text.json'),
                '--validation_file',
                token_blocks['validation_file'],
            ]
        )
    )
    directory = str(tmp_path / 'blocks' / 'validation')
    on_blocks = evaluate(
        *parse_eval_arguments(
            [*common, '--output_file', str(tmp_path / 'blocks.json'), '--validation_blocks', directory]
        )
    )

    assert on_blocks.num_blocks == on_text.num_blocks > 8
    assert on_blocks.metrics == on_text.metrics
    assert (on_blocks.validation_file, on_blocks.validation_blocks) == (None, [directory])
    assert 'validation_blocks' not in on_text.model_dump(mode='json')


@pytest.fixture
def blocks_of_4(train_config: dict[str, Any], tmp_path: Path) -> dict[str, Any]:
    """`train_config` at block_size 16 on random text of fewer than 1,000 lines, so that joining its blocks of 4
    meets no seam, and the same text written by `staticlms tokenize` at block_size 4 to the token block directories
    `train` and `validation` under `tmp_path / 'blocks4'`.

    Returns:
        The config of the run on the text.
    """
    train_config['train_file'] = _random_text(tmp_path / 'train.txt', 900, seed=0)
    train_config['validation_file'] = _random_text(tmp_path / 'valid.txt', 100, seed=1)
    for split, text in (('train', train_config['train_file']), ('validation', train_config['validation_file'])):
        main(
            ['tokenize', '--text_file', text, '--static_model_name_or_path', train_config['static_model_name_or_path']]
            + ['--block_size', '4', '--output_dir', str(tmp_path / 'blocks4' / split), '--cache_dir', str(tmp_path)]
        )
    return train_config | {
        'text_config_overrides': small_gpt2_overrides(n_embd=32, n_positions=16),
        'block_size': 16,
        'max_steps': 6,
        'per_device_train_batch_size': 4,
        'logging_steps': 1,
        'eval_strategy': 'steps',
        'eval_steps': 3,
        'max_eval_samples': 16,
    }


def _on_joined(config: dict[str, Any], tmp_path: Path) -> dict[str, Any]:
    del config['train_file'], config['validation_file']
    return config | {
        'train_blocks': [str(tmp_path / 'blocks4' / 'train')],
        'validation_blocks': [str(tmp_path / 'blocks4' / 'validation')],
        'join_token_blocks': True,
    }


def _logs(trainer: StaticLMTrainer) -> list[dict[str, float]]:
    return [{k: v for k, v in log.items() if not k.endswith(TIMES)} for log in trainer.state.log_history]


def test_training_on_joined_blocks_is_training_on_the_text_cut_at_the_larger_size(
    blocks_of_4: dict[str, Any], parse: Parse, tmp_path: Path
) -> None:
    joined = _on_joined(dict(blocks_of_4), tmp_path)
    batches = [list(build_trainer(parse(config)).get_train_dataloader()) for config in (blocks_of_4, joined)]
    assert len(batches[0]) > 1 and batches[0][0]['input_ids'].shape == (4, 16)
    for text_batch, block_batch in zip(*batches, strict=True):
        assert text_batch.keys() == block_batch.keys() == {'input_ids', 'labels'}
        for name in text_batch:
            assert text_batch[name].dtype == block_batch[name].dtype == torch.long
            assert torch.equal(text_batch[name], block_batch[name])

    text = _trained(blocks_of_4, parse, tmp_path / 'text')
    blocks = _trained(joined, parse, tmp_path / 'joined')
    assert _logs(text) == _logs(blocks)
    assert sum('eval_loss' in log for log in _logs(text)) == 2
    assert text.model is not None and blocks.model is not None
    weights, other = text.model.state_dict(), blocks.model.state_dict()
    assert all(torch.equal(weights[name], other[name]) for name in weights)


def test_a_run_on_joined_blocks_resumes_at_its_block(
    blocks_of_4: dict[str, Any], parse: Parse, tmp_path: Path
) -> None:
    config = _on_joined(dict(blocks_of_4), tmp_path) | {'save_strategy': 'steps', 'save_steps': 3}
    full = _trained(config, parse, tmp_path / 'run')
    resumed = build_trainer(parse(config | {'output_dir': str(tmp_path / 'run')}))
    resumed.train(resume_from_checkpoint=str(tmp_path / 'run' / 'checkpoint-3'))
    after = [
        [log for log in _logs(trainer) if log['step'] > 3 and 'train_loss' not in log] for trainer in (full, resumed)
    ]
    assert after[1] == after[0] and len(after[0]) >= 3
    assert full.model is not None and resumed.model is not None
    weights, other = full.model.state_dict(), resumed.model.state_dict()
    assert all(torch.equal(weights[name], other[name]) for name in weights)


def test_eval_on_joined_blocks_scores_the_blocks_of_the_text(
    blocks_of_4: dict[str, Any], parse: Parse, tmp_path: Path
) -> None:
    model = tmp_path / 'model'
    _trained(blocks_of_4 | {'max_steps': 2, 'eval_strategy': 'no'}, parse, model).save_model()
    common = ['--model_name_or_path', str(model), '--bootstrap_samples', '10', '--block_size', '16']
    on_text = evaluate(
        *parse_eval_arguments(
            [
                *common,
                '--output_file',
                str(tmp_path / 'text.json'),
                '--validation_file',
                blocks_of_4['validation_file'],
            ]
        )
    )
    directory = str(tmp_path / 'blocks4' / 'validation')
    flags = ['--output_file', str(tmp_path / 'joined.json'), '--validation_blocks', directory]
    on_blocks = evaluate(*parse_eval_arguments([*common, *flags, '--join_token_blocks', 'true']))

    assert on_blocks.num_blocks == on_text.num_blocks > 8
    assert on_blocks.metrics == on_text.metrics
    assert on_blocks.model_dump(mode='json')['join_token_blocks'] is True
    assert 'join_token_blocks' not in on_text.model_dump(mode='json')
    with pytest.raises(ValueError, match='join_token_blocks true reads 4 of its blocks as one'):
        evaluate(*parse_eval_arguments([*common, *flags]))
