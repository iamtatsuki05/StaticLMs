import math
from typing import Any

import pytest
import torch
from torch import nn

from staticlm.train.arguments import ParsedArguments
from staticlm.train.optimizers import ChainedOptimizer, muon_parameter_names
from staticlm.train.run import build_trainer
from staticlm.train.trainer import optimizer_state_metrics
from tests.staticlm.train.conftest import Parse

LM_TEXT_CONFIG = 'n_embd=32,n_layer=1,n_head=2,n_positions=8'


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
    config = _lm_config(train_config, parse, muon_learning_rate=0.01, custom_lr_scheduler=None, warmup_steps=4)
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
    training = {'max_steps': 6, 'custom_lr_scheduler': None, 'lr_scheduler_type': scheduler, 'logging_steps': 2}
    if scheduler == 'reduce_lr_on_plateau':
        training.update(eval_strategy='steps', eval_steps=2)
    trainer = build_trainer(_lm_config(train_config, parse, **training))
    trainer.train()
    logs = [e for e in trainer.state.log_history if 'loss' in e]
    assert len(logs) == 3 and all(('muon_learning_rate' in e) == (scheduler == 'polynomial') for e in logs)
