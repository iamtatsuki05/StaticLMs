import copy
from typing import Any

import pytest
import torch
from torch import nn

from staticlms.cli.train import build_trainer
from tests.cli.conftest import Parse
from tests.text_configs import small_gpt2_overrides


def _train(
    train_config: dict[str, Any], parse: Parse, **training: Any
) -> tuple[list[float], dict[str, torch.Tensor], nn.Module]:
    config = copy.deepcopy(train_config)
    config.update(max_steps=3, logging_steps=1, **training)
    trainer = build_trainer(parse(config))
    trainer.train()
    assert isinstance(trainer.model, nn.Module)
    losses = [entry['loss'] for entry in trainer.state.log_history if 'loss' in entry]
    return losses, {name: p.detach().clone() for name, p in trainer.model.named_parameters()}, trainer.model


def test_accumulating_quarter_batches_matches_one_full_batch(train_config: dict[str, Any], parse: Parse) -> None:
    # The block order is the same, so 4 micro-batches of 4 blocks hold the 16 blocks of one batch. SGD makes
    # the update proportional to the gradient; Adam divides by sqrt(v), which magnifies float rounding in the
    # near-zero gradient entries and would hide whether the accumulated gradient itself matches.
    full = _train(train_config, parse, per_device_train_batch_size=16, gradient_accumulation_steps=1, optim='sgd')
    accumulated = _train(
        train_config, parse, per_device_train_batch_size=4, gradient_accumulation_steps=4, optim='sgd'
    )

    assert accumulated[0] == pytest.approx(full[0], abs=1e-6)
    for name, value in full[1].items():
        torch.testing.assert_close(accumulated[1][name], value, rtol=0, atol=1e-7)


@pytest.mark.parametrize('every_n_layers', [1, 2])
def test_activation_checkpointing_keeps_the_training_run(
    train_config: dict[str, Any], parse: Parse, every_n_layers: int
) -> None:
    train_config['text_config_overrides'] = small_gpt2_overrides(n_embd=32, n_layer=4, n_positions=8)
    losses, weights, _ = _train(train_config, parse)
    ckpt_losses, ckpt_weights, model = _train(
        train_config,
        parse,
        activation_checkpointing=True,
        activation_checkpointing_kwargs={'every_n_layers': every_n_layers},
    )
    flags = [model.get_submodule(f'model.text_model.h.{i}').gradient_checkpointing for i in range(4)]
    assert flags == [i % every_n_layers == 0 for i in range(4)]

    assert ckpt_losses == pytest.approx(losses, abs=1e-6)
    for name, value in weights.items():
        torch.testing.assert_close(ckpt_weights[name], value, rtol=0, atol=1e-6)
