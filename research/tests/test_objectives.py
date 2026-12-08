"""The training-only objectives of `staticlms_research.objectives` and how `ResearchTrainer` applies them."""

from typing import Any

import pytest
import torch
from datasets import Dataset
from torch import nn
from transformers import TrainerCallback

from staticlms.cli.train import save_final_model
from staticlms.models.static_lm.modeling_static_lm import StaticLMForCausalLM
from staticlms_research.objectives import mask_inputs, next_chunk_targets
from staticlms_research.scaling import ABLATION_FAMILIES, FAMILIES, OBJECTIVE_FAMILIES, objective_grid
from staticlms_research.train import build_trainer
from staticlms_research.trainer import ResearchTrainer
from tests.cli.conftest import Parse
from tests.text_configs import small_gpt2_overrides

MASK_ID = 4  # [MASK] of tests.text_data.SPECIAL_TOKENS


def test_a_next_chunk_target_is_the_mean_of_the_tokens_after_its_position() -> None:
    table = torch.randn(40, 8)
    tokens = torch.randint(0, 40, (2, 10))

    targets = next_chunk_targets(tokens, table, 3)

    assert targets.shape == (2, 7, 8)  # the last 3 positions have no whole chunk before the block's end
    for t in range(7):
        torch.testing.assert_close(targets[:, t], table[tokens[:, t + 1 : t + 4]].mean(dim=1))


@pytest.mark.parametrize('changed', range(10))
def test_a_token_enters_only_the_targets_of_the_positions_before_it(changed: int) -> None:
    table = torch.randn(40, 8)
    tokens = torch.randint(0, 39, (1, 10))
    other = tokens.clone()
    other[0, changed] += 1

    moved = (next_chunk_targets(tokens, table, 3) != next_chunk_targets(other, table, 3)).any(dim=-1)[0]

    assert moved.nonzero().flatten().tolist() == [t for t in range(7) if changed - 3 <= t < changed]


def test_a_block_without_a_whole_chunk_is_refused() -> None:
    with pytest.raises(ValueError, match='no position followed by a chunk of 4'):
        next_chunk_targets(torch.zeros(1, 4, dtype=torch.long), torch.randn(5, 2), 4)


def test_masking_replaces_tokens_at_the_rate_and_keeps_the_others() -> None:
    tokens = torch.randint(5, 40, (100, 10_000))

    masked = mask_inputs(tokens, 0.15, MASK_ID, torch.Generator().manual_seed(0))

    replaced = masked != tokens
    assert (masked[replaced] == MASK_ID).all()
    assert abs(replaced.float().mean().item() - 0.15) < 0.002  # 1e6 draws: standard error 0.00036


@pytest.fixture
def static_config(train_config: dict[str, Any]) -> dict[str, Any]:
    """`train_config` for a tiny StaticLM (GPT-2 body) on blocks of 16 tokens."""
    for key in ('custom_lr_scheduler', 'decay_all_parameters'):
        train_config.pop(key)
    train_config.update(
        model_type='static_lm',
        config_overrides='input_embedding=static_small,output_embedding=learned',
        text_config_overrides=small_gpt2_overrides(n_embd=32, n_positions=16),
        max_steps=6,
        eval_strategy='steps',
        eval_steps=3,
    )
    return train_config


def _record_inputs(model: nn.Module) -> list[dict[str, torch.Tensor]]:
    """The `input_ids` and `labels` of every call of `model`, as it receives them."""
    calls: list[dict[str, torch.Tensor]] = []

    def record(module: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
        calls.append({key: kwargs[key].clone() for key in ('input_ids', 'labels') if key in kwargs})

    model.register_forward_pre_hook(record, with_kwargs=True)
    return calls


def test_masking_changes_training_inputs_only_and_never_the_labels(
    static_config: dict[str, Any], parse: Parse
) -> None:
    trainer = build_trainer(parse(static_config, '--input_mask_rate', '0.5'))
    assert trainer.model is not None
    calls = _record_inputs(trainer.model)
    batch = next(iter(trainer.get_train_dataloader()))

    trainer.compute_loss(trainer.model.train(), dict(batch))
    trainer.compute_loss(trainer.model.eval(), dict(batch))
    trainer.evaluate()

    training, evaluation, *scoring = calls
    assert torch.equal(training['labels'], batch['labels'])
    replaced = training['input_ids'] != batch['input_ids']
    assert replaced.any() and (training['input_ids'][replaced] == MASK_ID).all()
    assert torch.equal(evaluation['input_ids'], batch['input_ids'])
    assert scoring and all((call['input_ids'] != MASK_ID).all() for call in scoring)


def test_the_next_chunk_head_trains_and_stays_out_of_the_saved_model(
    static_config: dict[str, Any], parse: Parse
) -> None:
    arguments = parse(static_config, '--next_chunk_loss_weight', '0.2', '--next_chunk_size', '4')
    trainer = build_trainer(arguments)
    assert isinstance(trainer, ResearchTrainer) and trainer.next_chunk_head is not None
    start = trainer.next_chunk_head.weight.detach().clone()
    # The plain model of these arguments: the saved model must hold its weights and nothing else.
    plain = build_trainer(parse(static_config)).model
    assert plain is not None

    trainer.train()
    saved = save_final_model(trainer)

    assert not torch.equal(trainer.next_chunk_head.weight, start)
    assert any('next_chunk_loss' in log for log in trainer.state.log_history)
    reloaded = StaticLMForCausalLM.from_pretrained(saved).eval()
    assert reloaded.state_dict().keys() == plain.state_dict().keys()
    tokens = torch.randint(0, 40, (2, 16))
    model = trainer.model
    assert model is not None
    with torch.no_grad():
        torch.testing.assert_close(reloaded(tokens).logits, model.eval()(tokens).logits)


def test_the_dev_loss_of_a_run_with_the_head_is_the_plain_cross_entropy(
    static_config: dict[str, Any], parse: Parse
) -> None:
    trainer = build_trainer(parse(static_config, '--next_chunk_loss_weight', '0.2', '--next_chunk_size', '4'))
    trainer.train()
    model = trainer.model
    assert model is not None and isinstance(trainer.eval_dataset, Dataset)
    blocks = torch.tensor(trainer.eval_dataset['input_ids'])

    with torch.no_grad():
        plain = model.eval()(blocks, labels=blocks).loss

    assert trainer.evaluate()['eval_loss'] == pytest.approx(plain.item(), rel=1e-5)


def test_a_run_with_the_head_does_not_resume(static_config: dict[str, Any], parse: Parse) -> None:
    trainer = build_trainer(parse(static_config, '--next_chunk_loss_weight', '0.2', '--next_chunk_size', '4'))
    with pytest.raises(ValueError, match='cannot resume'):
        trainer.train(resume_from_checkpoint='checkpoint-2')


def test_the_objective_runs_differ_from_their_control_only_by_the_objective() -> None:
    grid = objective_grid()

    flags = {rule['when']['family'][0]: rule['flags'] for rule in grid['rules']}
    assert grid['axes']['family'].keys() == {'static', 'nextchunk', 'meap'}
    assert grid['axes']['seed'] == {f's{n}': f'--seed {n} --data_seed {n}' for n in (0, 1, 2)}
    for family, objective in (('nextchunk', FAMILIES['nextchunk'].objective), ('meap', '--input_mask_rate 0.15')):
        assert objective and flags[family].replace(f' {objective}', '') == flags['static']


def test_the_objective_families_stay_out_of_the_ablation_table() -> None:
    assert not set(OBJECTIVE_FAMILIES) & set(ABLATION_FAMILIES)


def _head_trainer(static_config: dict[str, Any], parse: Parse, *flags: str) -> ResearchTrainer:
    trainer = build_trainer(parse(static_config, '--next_chunk_loss_weight', '0.2', '--next_chunk_size', '4', *flags))
    assert isinstance(trainer, ResearchTrainer) and trainer.next_chunk_head is not None
    return trainer


def test_the_head_starts_every_step_without_a_gradient(static_config: dict[str, Any], parse: Parse) -> None:
    trainer = _head_trainer(static_config, parse)
    head = trainer.next_chunk_head
    assert head is not None
    weight = head.weight
    seen: list[float] = []

    class BeforeStep(TrainerCallback):
        def on_step_begin(self, *args: Any, **kwargs: Any) -> None:
            seen.append(0.0 if weight.grad is None else weight.grad.abs().sum().item())

    trainer.add_callback(BeforeStep())
    trainer.train()

    assert len(seen) == 6 and not any(seen)


def test_the_next_chunk_loss_reaches_the_body(static_config: dict[str, Any], parse: Parse) -> None:
    trainer = _head_trainer(static_config, parse)
    plain = build_trainer(parse(static_config))
    batch = next(iter(trainer.get_train_dataloader()))
    gradients = []
    for each in (trainer, plain):
        model = each.model
        assert isinstance(model, StaticLMForCausalLM)
        model.train()
        each.compute_loss(model, dict(batch)).backward()
        gradients.append(
            torch.cat([p.grad.flatten() for p in model.model.text_model.parameters() if p.grad is not None])
        )

    assert not torch.allclose(
        gradients[0], gradients[1]
    )  # the same weights and batch: the difference is the next-chunk loss


def test_training_clips_the_head_with_the_model(static_config: dict[str, Any], parse: Parse) -> None:
    trainer = _head_trainer(static_config, parse, '--max_grad_norm', '1e-3')
    model, head = trainer.model, trainer.next_chunk_head
    assert model is not None and head is not None
    parameters, head_weight = [*model.parameters(), *head.parameters()], head.weight
    norms: list[tuple[float, float]] = []

    class BeforeOptimizerStep(TrainerCallback):
        def on_pre_optimizer_step(self, *args: Any, **kwargs: Any) -> None:
            grads = [p.grad for p in parameters if p.grad is not None]
            total = torch.linalg.vector_norm(torch.stack([g.norm() for g in grads])).item()
            norms.append((total, 0.0 if head_weight.grad is None else head_weight.grad.norm().item()))

    trainer.add_callback(BeforeOptimizerStep())
    trainer.train()

    assert len(norms) == 6
    assert all(total <= 1.01e-3 and head_norm > 0 for total, head_norm in norms)


@pytest.mark.parametrize('flag', ['fp16', 'use_muon'])
def test_the_head_is_refused_where_its_optimizer_group_would_not_be_stepped(
    static_config: dict[str, Any], parse: Parse, monkeypatch: pytest.MonkeyPatch, flag: str
) -> None:
    arguments = parse(static_config, '--next_chunk_loss_weight', '0.2', '--next_chunk_size', '4')
    monkeypatch.setattr(arguments.training_args, flag, True)
    with pytest.raises(ValueError, match='one process on one device, without fp16 or use_muon'):
        build_trainer(arguments)


def test_the_head_is_refused_under_data_parallel(
    static_config: dict[str, Any], parse: Parse, monkeypatch: pytest.MonkeyPatch
) -> None:
    arguments = parse(static_config, '--next_chunk_loss_weight', '0.2', '--next_chunk_size', '4')
    monkeypatch.setattr(type(arguments.training_args), 'n_gpu', property(lambda self: 2))
    with pytest.raises(ValueError, match='one process on one device'):
        build_trainer(arguments)
