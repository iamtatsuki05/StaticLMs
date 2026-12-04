import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from safetensors.torch import load_file

from staticlm import StaticLMConfig, StaticLMForCausalLM
from staticlm.models.static_lm.configuration_static_lm import DEFAULT_TEXT_CONFIG
from staticlm.tensor_parallel import tensor_parallel_plan
from tests.cli.conftest import Parse
from tests.cli.distributed_worker import run_workers
from tests.text_data import FIRST_WORD_ID, write_text

BODIES = {
    'llama': {
        'model_type': 'llama',
        'hidden_size': 32,
        'num_hidden_layers': 2,
        'num_attention_heads': 4,
        'num_key_value_heads': 2,
        'intermediate_size': 45,
        'max_position_embeddings': 8,
    },
    'lfm2': {
        'model_type': 'lfm2',
        'hidden_size': 32,
        'num_hidden_layers': 2,
        'num_attention_heads': 4,
        'num_key_value_heads': 2,
        'intermediate_size': 45,
        'layer_types': ['conv', 'full_attention'],
        'max_position_embeddings': 8,
        'conv_L_cache': 3,
        'block_auto_adjust_ff_dim': False,
        'tie_word_embeddings': False,
        'pad_token_id': None,
    },
}
SHARED = {'vocab_size': 1, 'bos_token_id': None, 'eos_token_id': None}


def _model_config(tmp_path: Path, body: str, output: str = 'learned') -> str:
    path = tmp_path / f'{body}_{output}.json'
    config = {
        'model_type': 'static_lm',
        'input_embedding': 'static_small',
        'output_embedding': output,
        'text_config': BODIES[body] | SHARED,
    }
    path.write_text(json.dumps(config))
    return str(path)


def _losses(rank: dict[str, Any], key: str) -> list[float]:
    return [entry[key] for entry in rank['log_history'] if key in entry]


@pytest.mark.parametrize('output', ['learned', 'static'])
@pytest.mark.parametrize('body', ['llama', 'lfm2'])
def test_tensor_parallel_training_equals_one_process(
    train_config: dict[str, Any], tmp_path: Path, body: str, output: str
) -> None:
    # Random words, so that the loss keeps moving over the steps compared.
    write_text(Path(train_config['train_file']), np.random.default_rng(1).integers(FIRST_WORD_ID, 40, (200, 100)))
    del train_config['model_type'], train_config['config_overrides'], train_config['text_config_overrides']
    train_config.update(
        config_name=_model_config(tmp_path, body, output),
        max_steps=6,
        logging_steps=1,
        eval_strategy='steps',
        eval_steps=3,
        gradient_accumulation_steps=2,
        per_device_train_batch_size=8,
        # 24 validation blocks in batches of 5: a short last batch, which a gather over the group would miscount.
        per_device_eval_batch_size=5,
        max_grad_norm=0.5,
    )
    single = run_workers(train_config | {'output_dir': str(tmp_path / 'one')}, tmp_path / 'one', 1, num_batches=0)
    split = run_workers(
        train_config | {'output_dir': str(tmp_path / 'two'), 'parallelism_config': {'tp_size': 2}},
        tmp_path / 'two',
        2,
        num_batches=0,
        worker=str(Path(__file__).with_name('tensor_parallel_worker.py')),
        pythonpath=(Path(__file__).parents[2],),
    )
    # Also the logged statistics of the split weights, and the tokens of the shared batch counted once.
    for key in (
        'loss',
        'eval_loss',
        'grad_norm',
        'optimizer/momentum_l2',
        'optimizer/weight_abs_max',
        'num_input_tokens_seen',
    ):
        expected = _losses(single[0], key)
        assert expected
        for rank in split:
            np.testing.assert_allclose(_losses(rank, key), expected, rtol=2e-5, err_msg=key)
    one = load_file(tmp_path / 'one' / 'final' / 'model.safetensors')
    two = load_file(tmp_path / 'two' / 'final' / 'model.safetensors')
    assert one.keys() == two.keys()
    for name in one:
        torch.testing.assert_close(two[name], one[name], rtol=1e-4, atol=1e-5, msg=name)


def test_the_vocabulary_is_split_only_for_a_learned_output() -> None:
    config = StaticLMConfig(vocab_size=20, embedding_size=4, output_embedding='static', text_config=BODIES['llama'])
    assert 'lm_head' not in tensor_parallel_plan(StaticLMForCausalLM(config, torch.randn(20, 4)), 2)


@pytest.mark.parametrize(
    ('text_config', 'match'),
    [
        (BODIES['llama'] | {'num_key_value_heads': 2}, 'num_key_value_heads=2 divisible'),
        # 4 heads of 8 dimensions, but 34 convolution channels.
        (BODIES['lfm2'] | {'hidden_size': 34, 'num_key_value_heads': 4, 'head_dim': 8}, 'hidden_size=34 divisible'),
        (DEFAULT_TEXT_CONFIG | {'n_embd': 32}, "bodies \\['lfm2', 'llama'\\], not 'gpt2'"),
    ],
    ids=['key/value heads', 'convolution channels', 'GPT-2 body'],
)
def test_a_body_that_does_not_split_is_refused(text_config: dict[str, Any], match: str) -> None:
    config = StaticLMConfig(vocab_size=20, embedding_size=4, text_config=text_config)
    with pytest.raises(ValueError, match=match):
        tensor_parallel_plan(StaticLMForCausalLM(config, torch.randn(20, 4)), 4)


def test_a_vocabulary_that_leaves_a_process_no_output_rows_is_refused() -> None:
    # 6 rows over 4 processes are split 2, 2, 2, 0.
    text_config = BODIES['llama'] | {'num_key_value_heads': 4}
    config = StaticLMConfig(vocab_size=6, embedding_size=4, text_config=text_config)
    with pytest.raises(ValueError, match='vocab_size=6 leaves a process without rows'):
        tensor_parallel_plan(StaticLMForCausalLM(config, torch.randn(6, 4)), 4)


@pytest.mark.parametrize(
    ('settings', 'match'),
    [
        ({}, r'tp_size \(2\) must equal the number of processes \(1\)'),
        ({'use_muon': True}, 'use_muon orthogonalizes whole weight matrices'),
        ({'parallelism_config': {'tp_size': 2, 'dp_replicate_size': 2}}, 'dp_replicate_size=2: only tp_size'),
        ({'save_strategy': 'steps'}, 'cannot resume from a checkpoint; set save_strategy no'),
        ({'resume_from_checkpoint': 'out/checkpoint-3'}, 'cannot resume from a checkpoint'),
    ],
)
def test_settings_tensor_parallelism_cannot_run_are_refused(
    train_config: dict[str, Any], parse: Parse, monkeypatch: pytest.MonkeyPatch, settings: dict[str, Any], match: str
) -> None:
    monkeypatch.setenv('WORLD_SIZE', '2' if settings else '1')
    train_config.update({'parallelism_config': {'tp_size': 2}} | settings)
    with pytest.raises(ValueError, match=match):
        parse(train_config)


def test_tensor_parallel_training_with_learning_rate_multipliers_equals_one_process(
    train_config: dict[str, Any], tmp_path: Path
) -> None:
    write_text(Path(train_config['train_file']), np.random.default_rng(1).integers(FIRST_WORD_ID, 40, (200, 100)))
    del train_config['model_type'], train_config['config_overrides'], train_config['text_config_overrides']
    train_config.update(
        config_name=_model_config(tmp_path, 'lfm2', 'learned'),
        max_steps=4,
        logging_steps=1,
        per_device_train_batch_size=8,
        weight_decay=0.01,
        learning_rate_multipliers={'input': 3.0, 'body.conv': 2.0, 'output': 0.5},
    )
    single = run_workers(train_config | {'output_dir': str(tmp_path / 'one')}, tmp_path / 'one', 1, num_batches=0)
    split = run_workers(
        train_config | {'output_dir': str(tmp_path / 'two'), 'parallelism_config': {'tp_size': 2}},
        tmp_path / 'two',
        2,
        num_batches=0,
        worker=str(Path(__file__).with_name('tensor_parallel_worker.py')),
        pythonpath=(Path(__file__).parents[2],),
    )
    unscaled = run_workers(
        {k: v for k, v in train_config.items() if k != 'learning_rate_multipliers'}
        | {'output_dir': str(tmp_path / 'plain')},
        tmp_path / 'plain',
        1,
        num_batches=0,
    )
    expected = _losses(single[0], 'loss')
    assert _losses(unscaled[0], 'loss')[1:] != pytest.approx(expected[1:], rel=1e-4)  # the multipliers took effect
    for rank in split:
        np.testing.assert_allclose(_losses(rank, 'loss'), expected, rtol=2e-5)
