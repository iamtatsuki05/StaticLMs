from pathlib import Path
from typing import Any

import pytest
import torch
from torch import nn
from transformers import SchedulerType, Trainer

from staticlms import StaticLMConfig
from staticlms.cli.arguments import ArgumentsError
from staticlms.cli.train import build_trainer
from staticlms.models.static_lm.modeling_static_lm import (
    StaticLMForCausalLM,
    StaticLMForMaskedLM,
    StaticLMForSequenceClassification,
    StaticLMModel,
)
from staticlms.optimization import (
    ChainedOptimizer,
    build_muon_optimizer,
    parameter_components,
    scale_component_rates,
)
from staticlms.trainer import StaticLMTrainer
from tests.cli.conftest import Parse
from tests.text_configs import SMALL_GPT2, small_gpt2_overrides

SCHEDULES: dict[str, dict[str, Any]] = {
    'linear': {},
    'cosine_with_min_lr': {'lr_scheduler_kwargs': {'min_lr_rate': 0.1}},
    'warmup_stable_decay': {
        'lr_scheduler_kwargs': {'num_decay_steps': 12, 'decay_type': 'linear', 'min_lr_ratio': 0.0}
    },
    'constant_with_warmup': {},
}


def _trainer(train_config: dict[str, Any], parse: Parse, **training: Any) -> StaticLMTrainer:
    train_config.update(
        config_overrides='input_embedding=static_small',
        text_config_overrides=small_gpt2_overrides(n_embd=32, n_layer=2, n_head=2, n_positions=8),
    )
    return build_trainer(parse(train_config | training))


def _groups(trainer: StaticLMTrainer) -> list[dict[str, Any]]:
    """The optimizer's groups, with parameter names in place of the parameters."""
    assert trainer.model is not None and trainer.optimizer is not None
    names = {id(p): name for name, p in trainer.model.named_parameters()}
    return [{**g, 'params': [names[id(p)] for p in g['params']]} for g in trainer.optimizer.param_groups]


def _rates(trainer: StaticLMTrainer) -> dict[str, float]:
    return {name: g['lr'] for g in _groups(trainer) for name in g['params']}


@pytest.mark.parametrize('use_muon', [False, True])
def test_without_multipliers_the_optimizer_and_its_schedule_are_unchanged(
    train_config: dict[str, Any], parse: Parse, use_muon: bool
) -> None:
    trainer = _trainer(train_config, parse, weight_decay=0.01, use_muon=use_muon)
    assert trainer.args.lr_scheduler_type == SchedulerType.WARMUP_STABLE_DECAY  # the default schedule
    trainer.create_optimizer_and_scheduler(num_training_steps=40)
    reference = _trainer(train_config, parse, weight_decay=0.01, use_muon=use_muon)
    if use_muon:
        assert reference.model is not None
        other_cls, other_kwargs = reference.get_optimizer_cls_and_kwargs(reference.args)
        reference.optimizer = build_muon_optimizer(
            reference.model,
            other_cls,
            other_kwargs,
            reference.get_decay_parameter_names(reference.model),
            0.01,
            reference.args.muon_learning_rate,
            reference.args.muon_momentum,
        )
    else:
        Trainer.create_optimizer(reference)
    reference.create_scheduler(num_training_steps=40)
    for _ in range(40):
        assert _groups(trainer) == _groups(reference)
        for t in (trainer, reference):
            assert t.optimizer is not None and t.lr_scheduler is not None
            t.optimizer.step()
            t.lr_scheduler.step()


@pytest.mark.parametrize('schedule', sorted(SCHEDULES))
def test_each_component_trains_at_its_multiple_of_the_scheduled_rate(
    train_config: dict[str, Any], parse: Parse, schedule: str
) -> None:
    training = {'weight_decay': 0.01, 'lr_scheduler_type': schedule, **SCHEDULES[schedule]}
    plain = _trainer(train_config, parse, **training)
    scaled = _trainer(train_config, parse, learning_rate_multipliers={'input': 3.0, 'output': 0.5}, **training)
    for trainer in (plain, scaled):
        trainer.create_optimizer_and_scheduler(num_training_steps=40)
    assert scaled.model is not None
    multipliers = {'input': 3.0, 'output': 0.5}
    components = parameter_components(scaled.model, multipliers)
    assert {name for name, c in components.items() if c is None} == {
        name for name in components if name.startswith('model.text_model.')
    }
    decay = {name: g['weight_decay'] for g in _groups(plain) for name in g['params']}
    assert {name: g['weight_decay'] for g in _groups(scaled) for name in g['params']} == decay
    for step in range(40):
        plain_rates, scaled_rates = _rates(plain), _rates(scaled)
        assert scaled_rates.keys() == plain_rates.keys() == components.keys()
        for name, rate in plain_rates.items():
            factor = multipliers.get(components[name] or '', 1.0)
            assert scaled_rates[name] == pytest.approx(rate * factor, abs=1e-12), (step, name)
        for trainer in (plain, scaled):
            assert trainer.optimizer is not None and trainer.lr_scheduler is not None
            trainer.optimizer.step()
            trainer.lr_scheduler.step()


def test_the_groups_and_their_order_follow_the_model_not_the_mapping(
    train_config: dict[str, Any], parse: Parse
) -> None:
    orders = []
    for multipliers in ({'output': 0.5, 'input': 3.0}, {'input': 3.0, 'output': 0.5}):
        trainer = _trainer(train_config, parse, weight_decay=0.01, learning_rate_multipliers=multipliers)
        trainer.create_optimizer()
        orders.append(_groups(trainer))
    assert orders[0] == orders[1]
    # The unscaled groups first (decayed, not decayed), then each group's input part, then its output part.
    assert [(g['lr'], g['weight_decay']) for g in orders[0]] == [
        (3e-3, 0.01),
        (3e-3, 0.0),
        (pytest.approx(9e-3), 0.01),
        (pytest.approx(1.5e-3), 0.01),
        (pytest.approx(9e-3), 0.0),
        (pytest.approx(1.5e-3), 0.0),
    ]
    assert all(name.startswith('model.text_model.') for g in orders[0][:2] for name in g['params'])


def test_a_tied_table_trains_with_the_input(train_config: dict[str, Any], parse: Parse) -> None:
    train_config['config_overrides'] = 'input_embedding=learned,output_embedding=tied'
    trainer = build_trainer(parse(train_config | {'learning_rate_multipliers': {'output': 2.0}}))
    trainer.create_optimizer()
    rates = _rates(trainer)
    assert rates['lm_head.bias'] == pytest.approx(6e-3)
    assert rates['model.input_embedding.embedding.weight'] == pytest.approx(3e-3)


def test_muon_matrices_take_the_multiplier_and_the_logged_rates_stay_unscaled(
    train_config: dict[str, Any], parse: Parse
) -> None:
    trainer = _trainer(
        train_config,
        parse,
        use_muon=True,
        muon_learning_rate=0.01,
        max_steps=6,
        logging_steps=2,
        learning_rate_multipliers={'input': 3.0},
    )
    trainer.create_optimizer()
    optimizer = trainer.optimizer
    assert isinstance(optimizer, ChainedOptimizer)
    rates = _rates(trainer)
    assert rates['model.input_embedding.proj.weight'] == pytest.approx(0.03)  # Muon's matrix
    assert rates['model.input_embedding.small.weight'] == pytest.approx(9e-3)  # Adam's table
    assert rates['model.text_model.h.0.attn.c_attn.weight'] == pytest.approx(0.01)
    assert optimizer.param_groups == [g for m in optimizer.optimizers.values() for g in m.param_groups]
    trainer.train()
    logs = [e for e in trainer.state.log_history if 'loss' in e]
    assert logs and all(e['muon_learning_rate'] == pytest.approx(e['learning_rate'] * 0.01 / 3e-3) for e in logs)


@pytest.mark.parametrize('use_muon', [False, True])
def test_a_resumed_run_restores_the_same_groups_and_continues_the_run(
    train_config: dict[str, Any], parse: Parse, use_muon: bool
) -> None:
    training = {
        'max_steps': 6,
        'save_strategy': 'steps',
        'save_steps': 3,
        'logging_steps': 1,
        'weight_decay': 0.01,
        'use_muon': use_muon,
        'learning_rate_multipliers': {'input': 3.0, 'output': 0.5},
    }
    full = _trainer(dict(train_config), parse, **training)
    full.train()
    resumed = _trainer(dict(train_config), parse, **training)
    resumed.train(resume_from_checkpoint=f'{train_config["output_dir"]}/checkpoint-3')
    assert _groups(resumed) == _groups(full)
    losses = [[e['loss'] for e in t.state.log_history if 'loss' in e] for t in (full, resumed)]
    assert losses[1] == pytest.approx(losses[0], rel=1e-4)


def test_the_multipliers_can_be_given_as_a_flag(train_config: dict[str, Any], parse: Parse) -> None:
    arguments = parse(train_config, '--learning_rate_multipliers', '{"input": 3, "body": 0.5}')
    assert arguments.training_args.learning_rate_multipliers == {'input': 3.0, 'body': 0.5}
    with pytest.raises(ArgumentsError, match='map component names to numbers'):
        parse(train_config, '--learning_rate_multipliers', '{"input": "fast"}')


def test_the_card_lists_the_multipliers(train_config: dict[str, Any], parse: Parse) -> None:
    trainer = _trainer(train_config, parse, max_steps=1, learning_rate_multipliers={'input': 3.0})
    trainer.train()
    trainer.create_model_card()
    assert trainer.args.output_dir is not None
    text = (Path(trainer.args.output_dir) / 'README.md').read_text()
    assert "- learning_rate_multipliers: {'input': 3.0}" in text


@pytest.mark.parametrize(
    ('multipliers', 'match'),
    [
        ({'inputs': 3.0}, "no component 'inputs'; its components are 'input', 'body', 'output'"),
        ({'input': 0.0}, 'positive and finite'),
        ({'input': float('inf')}, 'positive and finite'),
        ({'input': 'fast'}, 'valid number'),
    ],
)
def test_wrong_multipliers_are_refused(
    train_config: dict[str, Any], parse: Parse, multipliers: dict[str, Any], match: str
) -> None:
    with pytest.raises((ValueError, ArgumentsError), match=match):
        _trainer(train_config, parse, learning_rate_multipliers=multipliers)


def test_an_optimizer_that_builds_its_own_groups_is_refused(train_config: dict[str, Any], parse: Parse) -> None:
    with pytest.raises((ValueError, ArgumentsError), match='learning_rate_multipliers supports optim'):
        _trainer(train_config, parse, optim='adagrad', learning_rate_multipliers={'input': 3.0})


def test_a_component_without_trained_parameters_is_refused() -> None:
    config = StaticLMConfig(
        vocab_size=8,
        embedding_size=4,
        input_embedding='static',
        text_config={**SMALL_GPT2, 'n_embd': 8, 'n_layer': 1, 'n_head': 2, 'n_positions': 8},
    )
    model = StaticLMModel(config, torch.randn(8, 4))
    model.input_embedding.requires_grad_(False)
    with pytest.raises(ValueError, match=r"the components \['input'\] have no trained parameter"):
        parameter_components(model, {'input': 2.0})


def test_a_model_without_components_is_refused() -> None:
    with pytest.raises(ValueError, match='declares its components'):
        parameter_components(nn.Linear(2, 2), {'input': 2.0})


def test_every_trained_parameter_of_each_head_lies_in_one_component() -> None:
    config = StaticLMConfig(
        vocab_size=8,
        embedding_size=4,
        input_embedding='static_small',
        text_config={
            'model_type': 'bert',
            'hidden_size': 8,
            'num_hidden_layers': 1,
            'num_attention_heads': 2,
            'intermediate_size': 16,
            'max_position_embeddings': 8,
            'hidden_dropout_prob': 0.0,
            'attention_probs_dropout_prob': 0.0,
        },
    )
    masked = StaticLMForMaskedLM(config, torch.randn(8, 4))
    components = parameter_components(masked, {'output': 2.0})
    assert components.keys() == {name for name, p in masked.named_parameters() if p.requires_grad}
    assert {name for name, c in components.items() if c == 'output'} == {
        name for name in components if name.startswith(('transform.', 'lm_head.'))
    }
    classifier = StaticLMForSequenceClassification(config, torch.randn(8, 4))
    components = parameter_components(classifier, {'input': 1.0, 'body': 1.0, 'classifier': 2.0})
    assert {name for name, c in components.items() if c == 'classifier'} == {'classifier.weight', 'classifier.bias'}
    assert None not in components.values()


def _lfm2() -> StaticLMForCausalLM:
    config = StaticLMConfig(
        vocab_size=8,
        embedding_size=4,
        input_embedding='static_small',
        text_config={
            'model_type': 'lfm2',
            'hidden_size': 8,
            'num_hidden_layers': 3,
            'num_attention_heads': 2,
            'num_key_value_heads': 2,
            'intermediate_size': 16,
            'layer_types': ['conv', 'full_attention', 'conv'],
            'vocab_size': 1,
        },
    )
    return StaticLMForCausalLM(config, torch.randn(8, 4))


def test_a_kind_of_block_inside_the_body_takes_its_own_rate_over_the_bodys() -> None:
    model = _lfm2()
    assert list(model.component_modules()) == ['input', 'body', 'body.conv', 'body.full_attention', 'output']
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scale_component_rates(optimizer, model, {'body.conv': 2.0, 'body': 0.5})
    names = {id(p): name for name, p in model.named_parameters()}
    rates = {names[id(p)]: g['lr'] for g in optimizer.param_groups for p in g['params']}
    assert rates.keys() == set(names.values())
    for name, rate in rates.items():
        if name.startswith(('model.text_model.layers.0.', 'model.text_model.layers.2.')):
            assert rate == pytest.approx(2e-3), name  # the conv blocks, norms and feed-forward included
        elif name.startswith('model.text_model.'):
            assert rate == pytest.approx(5e-4), name  # the attention block and the final norm
        else:
            assert rate == pytest.approx(1e-3), name
    # The unscaled group, then the body's, then the conv blocks'.
    assert [g['lr'] for g in optimizer.param_groups] == [1e-3, pytest.approx(5e-4), pytest.approx(2e-3)]


def test_an_unknown_name_lists_the_names_of_the_model() -> None:
    with pytest.raises(
        ValueError,
        match="no component 'body.attention'; its components are 'input', 'body', "
        "'body.conv', 'body.full_attention', 'output'",
    ):
        parameter_components(_lfm2(), {'body.attention': 2.0})


@pytest.mark.parametrize(
    ('use_muon', 'multipliers'),
    [(True, {'body': 2.0}), (False, {'input': 2.0, 'body': 2.0, 'output': 2.0})],
)
def test_the_logged_rates_stay_unscaled_when_every_first_group_is_scaled(
    train_config: dict[str, Any], parse: Parse, use_muon: bool, multipliers: dict[str, float]
) -> None:
    # A learned input and output leave Muon only the body's matrices, all scaled; scaling every part leaves no
    # unscaled group at all.
    train_config.update(
        config_overrides='input_embedding=learned',
        text_config_overrides=small_gpt2_overrides(n_embd=32, n_head=2, n_positions=8),
    )
    training = {'max_steps': 4, 'logging_steps': 1, 'use_muon': use_muon, 'muon_learning_rate': 0.01}
    logs = []
    for given in (multipliers, None):
        trainer = build_trainer(parse(train_config | training | {'learning_rate_multipliers': given}))
        trainer.train()
        logs.append([e for e in trainer.state.log_history if 'loss' in e])
    for scaled, plain in zip(*logs, strict=True):
        assert scaled['learning_rate'] == pytest.approx(plain['learning_rate'])
        if use_muon:
            assert scaled['muon_learning_rate'] == pytest.approx(plain['muon_learning_rate'])


def test_multipliers_refuse_an_optimizer_given_to_the_trainer(train_config: dict[str, Any], parse: Parse) -> None:
    arguments = parse(train_config | {'learning_rate_multipliers': {'input': 2.0}})
    plain = build_trainer(parse(train_config))
    assert plain.model is not None
    optimizer = torch.optim.AdamW(plain.model.parameters())
    with pytest.raises(ValueError, match='cannot apply to one given'):
        StaticLMTrainer(model=plain.model, args=arguments.training_args, optimizers=(optimizer, None))
