import copy
from typing import Any

import pytest
import torch

from staticlm.train.run import build_trainer
from tests.staticlm.train.conftest import Parse


def _train(train_config: dict[str, Any], parse: Parse, **training: Any) -> tuple[list[float], dict[str, torch.Tensor]]:
    config = copy.deepcopy(train_config)
    config.update(max_steps=3, logging_steps=1, save_run_records=False, **training)
    trainer = build_trainer(parse(config))
    trainer.train()
    assert trainer.model is not None
    losses = [entry['loss'] for entry in trainer.state.log_history if 'loss' in entry]
    return losses, {name: p.detach().clone() for name, p in trainer.model.named_parameters()}


def test_accumulating_quarter_batches_matches_one_full_batch(train_config: dict[str, Any], parse: Parse) -> None:
    # The window stream is the same, so 4 micro-batches of 4 windows hold the 16 windows of one batch. SGD makes
    # the update proportional to the gradient; Adam divides by sqrt(v), which magnifies float rounding in the
    # near-zero gradient entries and would hide whether the accumulated gradient itself matches.
    full = _train(train_config, parse, per_device_train_batch_size=16, gradient_accumulation_steps=1, optim='sgd')
    accumulated = _train(
        train_config, parse, per_device_train_batch_size=4, gradient_accumulation_steps=4, optim='sgd'
    )

    assert accumulated[0] == pytest.approx(full[0], abs=1e-6)
    for name, value in full[1].items():
        torch.testing.assert_close(accumulated[1][name], value, rtol=0, atol=1e-7)


def test_activation_checkpointing_keeps_the_training_run(train_config: dict[str, Any], parse: Parse) -> None:
    train_config['config_overrides'] += ',num_hidden_layers=2'
    losses, weights = _train(train_config, parse)
    ckpt_losses, ckpt_weights = _train(train_config, parse, activation_checkpointing=True)

    assert ckpt_losses == pytest.approx(losses, abs=1e-6)
    for name, value in weights.items():
        torch.testing.assert_close(ckpt_weights[name], value, rtol=0, atol=1e-6)


def test_activation_checkpointing_rejects_a_recurrent_backbone(train_config: dict[str, Any], parse: Parse) -> None:
    train_config['config_overrides'] += ',backbone=gru'
    with pytest.raises(ValueError, match="backbone='gru'"):
        _train(train_config, parse, activation_checkpointing=True)
