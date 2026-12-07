import math
from typing import Any

import pytest
import torch
from torch import nn
from transformers import get_linear_schedule_with_warmup
from transformers.pytorch_utils import Conv1D

from staticlm import StaticLMConfig, StaticLMForSequenceClassification
from staticlm.cli.arguments import ParsedArguments
from staticlm.cli.train import build_trainer
from staticlm.optimization import ChainedOptimizer, build_muon_optimizer, muon_parameter_names
from staticlm.trainer import StaticLMTrainer, optimizer_state_metrics
from tests.cli.conftest import Parse
from tests.text_configs import small_gpt2_overrides

LM_TEXT_CONFIG = small_gpt2_overrides(n_embd=32, n_head=2, n_positions=8)


def _lm_config(train_config: dict[str, Any], parse: Parse, **training: Any) -> ParsedArguments:
    train_config.update(
        model_type='static_lm',
        config_overrides='input_embedding=static_small',
        text_config_overrides=LM_TEXT_CONFIG,
        use_muon=True,
        weight_decay=0.01,
        **training,
    )
    return parse(train_config)


def test_muon_takes_linear_weights_but_not_the_vocabulary_projection(
    train_config: dict[str, Any], parse: Parse
) -> None:
    trainer = build_trainer(_lm_config(train_config, parse))
    model = trainer.model
    assert isinstance(model, nn.Module)
    names = muon_parameter_names(model)
    assert 'model.text_model.h.0.attn.c_attn.weight' in names and 'model.input_embedding.proj.weight' in names
    assert 'lm_head.weight' not in names and 'model.input_embedding.small.weight' not in names

    optimizer = trainer.create_optimizer()
    assert isinstance(optimizer, ChainedOptimizer)
    adam, muon = optimizer.optimizers['adam'], optimizer.optimizers['muon']
    assert isinstance(muon, torch.optim.Muon)
    by_optimizer = [{id(p) for g in member.param_groups for p in g['params']} for member in (adam, muon)]
    trained = {id(p) for p in model.parameters() if p.requires_grad}
    assert by_optimizer[0] | by_optimizer[1] == trained and not by_optimizer[0] & by_optimizer[1]
    assert by_optimizer[1] == {id(model.get_parameter(name)) for name in names}
    assert all(p.ndim == 2 for g in muon.param_groups for p in g['params'])


@pytest.mark.parametrize(
    'output', ['static_small,output_small_size=4', 'static_init', 'small_only,output_small_size=4']
)
def test_muon_takes_the_output_projection_but_not_the_vocabulary_tables(
    train_config: dict[str, Any], parse: Parse, output: str
) -> None:
    config = _lm_config(train_config, parse)
    config.model_args.config_overrides = f'input_embedding=static_small,output_embedding={output}'
    trainer = build_trainer(config)
    model = trainer.model
    assert isinstance(model, nn.Module)

    optimizer = trainer.create_optimizer()

    assert isinstance(optimizer, ChainedOptimizer)
    adam, muon = (
        [id(p) for g in optimizer.optimizers[name].param_groups for p in g['params']] for name in ('adam', 'muon')
    )
    assert sorted(adam + muon) == sorted(id(p) for p in model.parameters() if p.requires_grad)
    head = model.get_submodule('lm_head')
    tables = [p for name, p in head.named_parameters() if name in ('small', 'rows_table')]
    assert tables and all(id(p) in adam for p in [*tables, model.get_parameter('lm_head.bias')])
    assert id(model.get_parameter('lm_head.proj.weight')) in muon


def test_muon_run_trains_and_logs_both_optimizers(train_config: dict[str, Any], parse: Parse) -> None:
    config = _lm_config(train_config, parse, muon_learning_rate=0.01, warmup_steps=4)
    trainer = build_trainer(config)
    trainer.train()

    logs = [e for e in trainer.state.log_history if 'loss' in e]
    assert logs[-1]['loss'] < logs[0]['loss']
    for e in logs:
        # One schedule scales both peaks: 3e-3 for Adam (the Trainer's learning_rate) and 0.01 for Muon.
        assert e['muon_learning_rate'] == pytest.approx(e['learning_rate'] * 0.01 / 3e-3)
        assert e['optimizer/muon_momentum_l2'] > 0 and e['optimizer/variance_l2'] > 0
        norms = math.hypot(e['optimizer/weight_l2'], e['optimizer/muon_weight_l2'])
        assert norms == pytest.approx(e['param_norm'], rel=1e-5)


def test_muon_state_round_trips(train_config: dict[str, Any], parse: Parse) -> None:
    trainer = build_trainer(_lm_config(train_config, parse, max_steps=3))
    trainer.train()
    optimizer = getattr(trainer.optimizer, 'optimizer', None)  # inside accelerate's wrapper
    assert isinstance(optimizer, ChainedOptimizer)
    state = optimizer.state_dict()
    assert state.keys() == {'adam', 'muon'}
    before = optimizer_state_metrics(optimizer)

    fresh = build_trainer(_lm_config(train_config, parse, max_steps=3))
    assert isinstance(fresh.model, nn.Module) and isinstance(trainer.model, nn.Module)
    fresh.model.load_state_dict(trainer.model.state_dict())
    restored = fresh.create_optimizer()
    restored.load_state_dict(state)
    assert optimizer_state_metrics(restored) == pytest.approx(before)
    with pytest.raises(ValueError, match='use_muon'):
        restored.load_state_dict(state['adam'])


def test_muon_resumes_from_a_checkpoint(train_config: dict[str, Any], parse: Parse) -> None:
    training = {'max_steps': 6, 'save_strategy': 'steps', 'save_steps': 3, 'logging_steps': 1}
    full = build_trainer(_lm_config(train_config, parse, **training))
    full.train()
    resumed = build_trainer(_lm_config(train_config, parse, **training))
    resumed.train(resume_from_checkpoint=f'{train_config["output_dir"]}/checkpoint-3')
    losses = [[e['loss'] for e in t.state.log_history if 'loss' in e] for t in (full, resumed)]
    assert losses[1] == pytest.approx(losses[0], rel=1e-4)


class _Conv1DAndLinear(nn.Module):
    """GPT-2's `mlp.c_fc` of width 16, stored `(in, out)` by `Conv1D`, and the same matrix as an `nn.Linear`."""

    def __init__(self) -> None:
        super().__init__()
        torch.manual_seed(0)
        self.conv, self.linear = Conv1D(64, 16), nn.Linear(16, 64, bias=False)
        with torch.no_grad():
            self.linear.weight.copy_(self.conv.weight.T)


def _muon_steps(
    model: _Conv1DAndLinear, gradients: list[torch.Tensor], state: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Step Muon under a warm-up and decay schedule with each gradient, given to both layers, after loading `state`.

    Returns:
        The state of the optimizer and the scheduler after the steps.
    """
    optimizer = build_muon_optimizer(model, torch.optim.AdamW, {'lr': 1e-3}, [], 0.01, 0.02, 0.95)
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=2, num_training_steps=8)
    if state is not None:
        optimizer.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler'])
    for gradient in gradients:
        model.conv.weight.grad, model.linear.weight.grad = gradient.clone(), gradient.T.clone()
        optimizer.step()
        scheduler.step()
    return {'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict()}


def test_muon_updates_a_conv1d_weight_as_the_same_linear_layer() -> None:
    # Muon scales an update by sqrt(max(1, rows / cols)) of the stored matrix: x1 for Conv1D's (16, 64) as stored,
    # x2 for the layer's (64, 16) as nn.Linear stores it.
    model = _Conv1DAndLinear()
    start = model.linear.weight.detach().clone()
    gradients = list(torch.randn(8, 16, 64))

    _muon_steps(model, gradients)

    torch.testing.assert_close(model.conv.weight.T, model.linear.weight, rtol=0, atol=0)
    assert not torch.equal(model.linear.weight, start)


def test_muon_continues_a_conv1d_weight_identically_after_loading_its_state() -> None:
    gradients = list(torch.randn(8, 16, 64))
    full = _Conv1DAndLinear()
    _muon_steps(full, gradients)

    resumed = _Conv1DAndLinear()
    state = _muon_steps(resumed, gradients[:4])
    restarted = _Conv1DAndLinear()
    restarted.load_state_dict(resumed.state_dict())
    _muon_steps(restarted, gradients[4:], state)

    for name, p in full.state_dict().items():
        torch.testing.assert_close(restarted.state_dict()[name], p, rtol=0, atol=0)


def test_muon_rejects_deepspeed(train_config: dict[str, Any], parse: Parse, tmp_path: Any) -> None:
    path = tmp_path / 'ds.json'
    path.write_text('{"zero_optimization": {"stage": 0}}')
    train_config.update(use_muon=True, deepspeed=str(path))
    with pytest.raises(ValueError, match='use_muon'):
        parse(train_config)


@pytest.mark.parametrize(
    'training',
    [{'muon_learning_rate': 0.0}, {'muon_momentum': 1.5}, {'optim': 'adagrad'}],
)
def test_muon_settings_are_checked(train_config: dict[str, Any], parse: Parse, training: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match='muon'):
        _lm_config(train_config, parse, **training)


@pytest.mark.parametrize('scheduler', ['polynomial', 'reduce_lr_on_plateau'])
def test_muon_runs_with_schedules_that_read_optimizer_defaults(
    train_config: dict[str, Any], parse: Parse, scheduler: str
) -> None:
    training = {'max_steps': 6, 'lr_scheduler_type': scheduler, 'logging_steps': 2}
    if scheduler == 'reduce_lr_on_plateau':
        training.update(eval_strategy='steps', eval_steps=2)
    trainer = build_trainer(_lm_config(train_config, parse, **training))
    trainer.train()
    logs = [e for e in trainer.state.log_history if 'loss' in e]
    assert len(logs) == 3 and all(('muon_learning_rate' in e) == (scheduler == 'polynomial') for e in logs)


def test_muon_excludes_the_sequence_classification_head() -> None:
    bert = {
        'model_type': 'bert',
        'hidden_size': 16,
        'num_hidden_layers': 1,
        'num_attention_heads': 2,
        'intermediate_size': 32,
        'max_position_embeddings': 16,
        'vocab_size': 1,
        'hidden_dropout_prob': 0.0,
        'attention_probs_dropout_prob': 0.0,
    }
    config = StaticLMConfig(
        vocab_size=20,
        embedding_size=8,
        input_embedding='static',
        text_config=bert,
    )
    config.num_labels = 1
    model = StaticLMForSequenceClassification(config, torch.randn(20, 8))

    names = muon_parameter_names(model)
    assert 'classifier.weight' not in names
    assert 'model.input_embedding.proj.weight' in names
    assert 'model.text_model.encoder.layer.0.attention.self.query.weight' in names

    optimizer = build_muon_optimizer(model, torch.optim.AdamW, {'lr': 1e-3}, [], 0.01, 0.02, 0.95)
    adam_ids = {id(p) for g in optimizer.optimizers['adam'].param_groups for p in g['params']}
    muon_ids = {id(p) for g in optimizer.optimizers['muon'].param_groups for p in g['params']}
    assert id(model.classifier.weight) in adam_ids and id(model.classifier.bias) in adam_ids
    assert id(model.classifier.weight) not in muon_ids


def test_next_micro_batch_seed_tracks_step_and_accumulation_without_double_advancing(
    train_config: dict[str, Any], parse: Parse
) -> None:
    seen: list[int] = []

    class _SeedRecordingTrainer(StaticLMTrainer):
        def compute_loss(
            self,
            model: nn.Module,
            inputs: dict[str, Any],
            return_outputs: bool = False,
            num_items_in_batch: torch.Tensor | int | None = None,
        ) -> Any:
            if model.training:
                seen.append(self.next_micro_batch_seed())
            return super().compute_loss(model, inputs, return_outputs, num_items_in_batch)

    parsed = _lm_config(
        train_config,
        parse,
        max_steps=2,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=2,
        seed=7,
    )
    base = build_trainer(parsed)
    trainer = _SeedRecordingTrainer(
        model=base.model,
        args=base.args,
        train_dataset=base.train_dataset,
        eval_dataset=base.eval_dataset,
        data_collator=base.data_collator,
        processing_class=base.processing_class,
    )
    trainer.train()

    expected = [
        7 * 1_000_003 + 0 * 1_009 + 0,
        7 * 1_000_003 + 0 * 1_009 + 1,
        7 * 1_000_003 + 1 * 1_009 + 0,
        7 * 1_000_003 + 1 * 1_009 + 1,
    ]
    assert seen == expected

    trainer.state.global_step = 5
    assert trainer.next_micro_batch_seed(base_seed=11) == 11 * 1_000_003 + 5 * 1_009 + 0
    assert trainer.next_micro_batch_seed(base_seed=11) == 11 * 1_000_003 + 5 * 1_009 + 1
    trainer.state.global_step = 6
    assert trainer.next_micro_batch_seed(base_seed=11) == 11 * 1_000_003 + 6 * 1_009 + 0
