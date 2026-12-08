"""A Transformer whose config has no `max_position_embeddings` (Bloom, Mamba, xLSTM, MPT) has no position limit."""

import json
from pathlib import Path
from typing import Any

import pytest
import torch
from transformers import AutoConfig

from staticlms import StaticLMConfig, StaticLMForCausalLM
from staticlms.cli.arguments import EvalArguments
from staticlms.cli.evaluate import evaluate
from staticlms.cli.train import train
from staticlms.data import DataArguments, resolve_block_size
from tests.cli.conftest import Parse

BLOCK = 8
BODIES: dict[str, dict[str, Any]] = {
    'bloom': {'hidden_size': 32, 'n_layer': 1, 'n_head': 4},
    'mamba': {'hidden_size': 32, 'num_hidden_layers': 1},
    # `mode: train` and a `chunk_size` that divides the block; the model unpacks the states, so they are returned.
    'xlstm': {
        'hidden_size': 32,
        'num_hidden_layers': 1,
        'num_heads': 4,
        'mode': 'train',
        'return_last_states': True,
        'chunk_size': 4,
    },
    'mpt': {'d_model': 32, 'n_layers': 1, 'n_heads': 4},
}
# Keeps its state in a cache class of its own, not in the DynamicCache that generate builds.
OWN_CACHE = ('xlstm',)


def _text_config(body: str) -> dict[str, Any]:
    config = AutoConfig.for_model(body, vocab_size=1, bos_token_id=None, eos_token_id=None, **BODIES[body])
    assert not hasattr(config, 'max_position_embeddings')
    return config.to_dict()


def _body_config(tmp_path: Path, train_config: dict[str, Any], body: str) -> None:
    (tmp_path / 'body').mkdir()
    text_config = _text_config(body)
    (tmp_path / 'body' / 'config.json').write_text(
        json.dumps({'model_type': 'static_lm', 'text_config': text_config, 'input_embedding': 'learned'})
    )
    del train_config['text_config_overrides']
    train_config.update(config_name=str(tmp_path / 'body'), max_steps=3)


@pytest.mark.parametrize('body', BODIES)
def test_a_body_without_a_position_limit_trains_and_is_scored(
    train_config: dict[str, Any], parse: Parse, tmp_path: Path, body: str
) -> None:
    _body_config(tmp_path, train_config, body)
    train_config['block_size'] = BLOCK

    saved = train(parse(train_config))

    evaluation = EvalArguments(
        model_name_or_path=str(saved),
        output_file=str(tmp_path / 'eval.json'),
        bootstrap_samples=20,
        per_device_eval_batch_size=4,
    )
    result = evaluate(evaluation, DataArguments(validation_file=train_config['validation_file'], block_size=BLOCK))
    assert result.block_size == BLOCK and result.num_blocks > 0
    assert result.metrics['ce']['mean'] > 0


@pytest.mark.parametrize('body', BODIES)
def test_a_body_without_a_position_limit_needs_block_size_and_the_error_names_it(
    train_config: dict[str, Any], parse: Parse, tmp_path: Path, body: str
) -> None:
    _body_config(tmp_path, train_config, body)

    with pytest.raises(ValueError, match='no max_position_embeddings.*set block_size'):
        train(parse(train_config))


def test_resolve_block_size_has_no_limit_without_max_position_embeddings() -> None:
    assert resolve_block_size(100, None) == 100
    assert resolve_block_size(None, 16) == 16
    with pytest.raises(ValueError, match='exceeds the max_position_embeddings'):
        resolve_block_size(17, 16)
    with pytest.raises(ValueError, match='set block_size'):
        resolve_block_size(None, None)


def _model(body: str) -> StaticLMForCausalLM:
    torch.manual_seed(0)
    config = StaticLMConfig(vocab_size=20, embedding_size=4, input_embedding='learned', text_config=_text_config(body))
    return StaticLMForCausalLM(config, torch.randn(20, 4)).eval()


@pytest.mark.parametrize('body', BODIES)
def test_the_forward_of_a_body_without_a_position_limit_checks_no_length(body: str) -> None:
    logits = _model(body)(torch.randint(0, 20, (2, 3 * BLOCK)), use_cache=False).logits

    assert logits.shape == (2, 3 * BLOCK, 20)


@pytest.mark.parametrize('body', BODIES)
def test_generate_with_a_cache_works_where_the_body_takes_a_dynamic_cache_and_says_why_not_where_it_does_not(
    body: str,
) -> None:
    model, prompt = _model(body), torch.tensor([[5, 6, 7]])

    if body in OWN_CACHE:
        with pytest.raises(ValueError, match='cache of its own.*cannot generate'):
            model.generate(prompt, max_new_tokens=4, do_sample=False)
    else:
        cached = model.generate(prompt, max_new_tokens=4, do_sample=False)
        assert cached.shape == (1, 7)
        assert torch.equal(cached, model.generate(prompt, max_new_tokens=4, do_sample=False, use_cache=False))
