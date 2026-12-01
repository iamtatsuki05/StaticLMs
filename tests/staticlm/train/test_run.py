import math
from itertools import pairwise
from pathlib import Path
from typing import Any

import pytest
import torch
from huggingface_hub.errors import StrictDataclassClassValidationError
from pydantic import ValidationError
from transformers import AutoModel, AutoModelForCausalLM

from staticlm import StaticLMForCausalLM
from staticlm.experimental import ReScanDecoder, SpanLM
from staticlm.train.arguments import TrainConfig
from staticlm.train.run import build_trainer, train


def test_train_saves_a_loadable_model(train_config: dict[str, Any]) -> None:
    final_dir = train(TrainConfig.model_validate(train_config))

    model = ReScanDecoder.from_pretrained(final_dir)
    assert final_dir == Path(train_config['training']['output_dir']) / 'final'
    assert model.config.vocab_size == 40 and model.config.conditioning == 'residual'


def _losses(trainer: Any) -> list[float]:
    return [entry['loss'] for entry in trainer.state.log_history if 'loss' in entry]


def test_tiny_training_loss_goes_down(train_config: dict[str, Any]) -> None:
    trainer = build_trainer(TrainConfig.model_validate(train_config))
    trainer.train()
    losses = _losses(trainer)
    assert len(losses) == 8
    assert losses[-1] < losses[0] - 0.5


def _lr_factors(train_config: dict[str, Any], **training: Any) -> list[float]:
    train_config['training'].update(training)
    trainer = build_trainer(TrainConfig.model_validate(train_config))
    trainer.create_optimizer_and_scheduler(num_training_steps=100)
    scheduler = trainer.lr_scheduler
    assert isinstance(scheduler, torch.optim.lr_scheduler.LambdaLR)
    return [scheduler.lr_lambdas[0](step) for step in range(100)]


def test_wsd_schedule_warms_up_holds_then_decays(train_config: dict[str, Any]) -> None:
    f = _lr_factors(
        train_config,
        custom_lr_scheduler=None,
        lr_scheduler_type='warmup_stable_decay',
        warmup_steps=0.1,
        lr_scheduler_kwargs={'num_decay_steps': 30, 'decay_type': 'cosine', 'min_lr_ratio': 0.0},
    )
    assert f[0] == pytest.approx(0.0) and f[5] == pytest.approx(0.5)
    assert all(v == pytest.approx(1.0) for v in f[10:70])
    assert f[85] == pytest.approx(0.5)
    assert all(a > b for a, b in pairwise(f[70:]))


def test_cosine_schedule_is_selected_by_name(train_config: dict[str, Any]) -> None:
    f = _lr_factors(train_config, custom_lr_scheduler=None, lr_scheduler_type='cosine', warmup_steps=10)
    assert f[5] == pytest.approx(0.5)
    assert f[10] == pytest.approx(1.0)
    assert f[55] == pytest.approx(0.5)


def test_prelim_cosine_matches_the_prelim_formula(train_config: dict[str, Any]) -> None:
    f = _lr_factors(train_config, custom_lr_scheduler='prelim_cosine', warmup_steps=10)
    for step in (0, 4, 9, 10, 50, 99):
        expected = min(1.0, (step + 1) / 10) * 0.5 * (1 + math.cos(math.pi * step / 100))
        assert f[step] == pytest.approx(expected)


def test_prelim_cosine_run_writes_a_model_card(train_config: dict[str, Any]) -> None:
    train_config['training']['max_steps'] = 2
    trainer = build_trainer(TrainConfig.model_validate(train_config))
    trainer.train()
    trainer.create_model_card()

    card = (Path(train_config['training']['output_dir']) / 'README.md').read_text()
    assert 'lr_scheduler_warmup_steps: 4' in card


@pytest.mark.parametrize(
    'conflict',
    [
        {'custom_lr_scheduler': 'no_such_schedule'},
        {'lr_scheduler_type': 'cosine'},
        {'lr_scheduler_kwargs': {'num_decay_steps': 30}},
    ],
    ids=['unknown name', 'with lr_scheduler_type', 'with lr_scheduler_kwargs'],
)
def test_custom_scheduler_rejects_conflicting_settings(train_config: dict[str, Any], conflict: dict[str, Any]) -> None:
    train_config['training'].update(conflict)
    with pytest.raises(ValueError):
        build_trainer(TrainConfig.model_validate(train_config))


@pytest.mark.parametrize('decay_all', [True, False])
def test_weight_decay_groups(train_config: dict[str, Any], decay_all: bool) -> None:
    train_config['training'].update(decay_all_parameters=decay_all, weight_decay=0.01)
    trainer = build_trainer(TrainConfig.model_validate(train_config))
    optimizer = trainer.create_optimizer()
    decay, no_decay = optimizer.param_groups[0], optimizer.param_groups[1]
    assert decay['weight_decay'] == 0.01 and no_decay['weight_decay'] == 0.0

    assert trainer.model is not None
    vectors = {id(p) for p in trainer.model.parameters() if p.dim() == 1}  # biases and LayerNorm parameters
    skipped = {id(p) for p in no_decay['params']}
    assert skipped == (set() if decay_all else vectors)


def test_unknown_config_keys_are_rejected(train_config: dict[str, Any]) -> None:
    train_config['model']['conditioning'] = 'mean'
    with pytest.raises(ValidationError):
        TrainConfig.model_validate(train_config)


def test_model_type_is_required(train_config: dict[str, Any]) -> None:
    del train_config['model']['architecture']
    with pytest.raises(ValidationError, match="Unable to extract tag using discriminator 'architecture'"):
        TrainConfig.model_validate(train_config)


@pytest.mark.parametrize(
    ('input_embedding', 'output_embedding'),
    [('learned', 'learned'), ('static', 'learned'), ('static', 'static'), ('static_init', 'static')],
)
def test_language_model_trains_and_reloads_with_its_table_unchanged(
    train_config: dict[str, Any], input_embedding: str, output_embedding: str
) -> None:
    train_config['model'] = {
        'architecture': 'static_lm',
        'input_embedding': input_embedding,
        'output_embedding': output_embedding,
        'hidden_size': 32,
        'num_hidden_layers': 1,
        'max_position_embeddings': 8,
    }
    # Fixed random rows of width 8 behind a projection learn the pattern more slowly than a learned table.
    train_config['training']['max_steps'] = 100
    trainer = build_trainer(TrainConfig.model_validate(train_config))
    assert isinstance(trainer.model, StaticLMForCausalLM)
    # The loss is a mean over the batch, so the Trainer must keep dividing it by the gradient accumulation steps.
    assert not trainer.model_accepts_loss_kwargs
    table = trainer.model.static_table.detach().clone()

    trainer.train()
    trainer.save_model(str(Path(train_config['training']['output_dir']) / 'final'))

    losses = _losses(trainer)
    assert losses[-1] < losses[0] - 0.5
    loaded = AutoModelForCausalLM.from_pretrained(Path(train_config['training']['output_dir']) / 'final')
    assert isinstance(loaded, StaticLMForCausalLM) and loaded.config.input_embedding == input_embedding
    assert loaded.config.output_embedding == output_embedding
    assert torch.equal(loaded.static_table, table)


@pytest.mark.parametrize(
    'extra', [{}, {'planner_only': True}, {'plan': 'oracle', 'plan_noise': 0.3}, {'plan': 'flow', 'plan_noise': 0.3}]
)
def test_span_model_trains_evaluates_and_reloads(train_config: dict[str, Any], extra: dict[str, Any]) -> None:
    train_config['model'] = {
        'architecture': 'span_lm',
        'hidden_size': 32,
        'planner_layers': 1,
        'max_position_embeddings': 8,
        'span_length': 4,
    } | extra
    train_config['training'].update(max_steps=100, eval_strategy='steps', eval_steps=50)
    trainer = build_trainer(TrainConfig.model_validate(train_config))
    trainer.train()
    final_dir = Path(train_config['training']['output_dir']) / 'final'
    trainer.save_model(str(final_dir))

    losses = _losses(trainer)
    assert losses[-1] < losses[0] - 0.5
    assert [entry['step'] for entry in trainer.state.log_history if 'eval_loss' in entry] == [50, 100]
    loaded = AutoModel.from_pretrained(final_dir)
    assert isinstance(loaded, SpanLM) and loaded.config.planner_only == extra.get('planner_only', False)


def test_span_option_combinations_are_checked_with_the_config(train_config: dict[str, Any]) -> None:
    train_config['model'] = {
        'architecture': 'span_lm',
        'max_position_embeddings': 8,
        'span_length': 4,
        'plan_noise': 0.3,
    }
    with pytest.raises(StrictDataclassClassValidationError, match='plan_noise applies to plan=oracle or flow only'):
        TrainConfig.model_validate(train_config)


def test_flow_standardization_is_fitted_on_training_windows(train_config: dict[str, Any]) -> None:
    train_config['model'] = {'architecture': 'span_lm', 'max_position_embeddings': 8, 'span_length': 4, 'plan': 'flow'}
    trainer = build_trainer(TrainConfig.model_validate(train_config))
    model = trainer.model
    assert isinstance(model, SpanLM)
    # The training file repeats 0..39, so every window's spans have the same few vectors: not the zero/one default.
    assert not torch.equal(model.flow.code_mean, torch.zeros_like(model.flow.code_mean))
    assert not torch.equal(model.flow.code_std, torch.ones_like(model.flow.code_std))
