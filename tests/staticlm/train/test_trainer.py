import json
import math
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import torch
from datasets import Dataset

from staticlm.train.run import build_trainer
from staticlm.train.trainer import is_log_spaced_save_step, optimizer_state_metrics
from tests.staticlm.train.conftest import Parse


def test_optimizer_state_metrics_match_adam_state() -> None:
    a, b = torch.nn.Parameter(torch.tensor([3.0, -4.0])), torch.nn.Parameter(torch.tensor([[12.0]]))
    optimizer = torch.optim.AdamW([a, b], lr=0.1, betas=(0.5, 0.5), weight_decay=0.0)
    assert optimizer_state_metrics(optimizer) == {}  # no state before the first step
    (a.sum() + 2 * b.sum()).backward()
    optimizer.step()

    metrics = optimizer_state_metrics(optimizer)
    # One step from zero: exp_avg = 0.5 * grad, exp_avg_sq = 0.5 * grad^2, with grad (1, 1) and (2).
    assert metrics['optimizer/momentum_l1'] == pytest.approx(2.0)
    assert metrics['optimizer/momentum_l2'] == pytest.approx(math.sqrt(1.5))
    assert metrics['optimizer/momentum_abs_max'] == pytest.approx(1.0)
    assert metrics['optimizer/variance_l1'] == pytest.approx(3.0)
    assert metrics['optimizer/variance_abs_max'] == pytest.approx(2.0)
    assert metrics['optimizer/variance_sqrt_l2'] == pytest.approx(math.sqrt(3.0))
    weights = torch.cat([a.detach().flatten(), b.detach().flatten()])
    assert metrics['optimizer/weight_l2'] == pytest.approx(weights.norm().item())
    assert metrics['optimizer/weight_abs_max'] == pytest.approx(weights.abs().max().item())
    assert len(metrics) == 12


def test_optimizer_state_metrics_skip_other_optimizers() -> None:
    weight = torch.nn.Parameter(torch.ones(2))
    optimizer = torch.optim.SGD([weight], lr=0.1, momentum=0.9)
    weight.sum().backward()
    optimizer.step()
    assert optimizer_state_metrics(optimizer) == {}


def test_logged_metrics(train_config: dict[str, Any], parse: Parse) -> None:
    train_config.update(max_steps=20, logging_steps=5, eval_strategy='steps', eval_steps=10)
    trainer = build_trainer(parse(train_config))
    trainer.train()

    train_logs = [e for e in trainer.state.log_history if 'loss' in e]
    eval_logs = [e for e in trainer.state.log_history if 'eval_loss' in e]
    assert len(train_logs) == 4 and len(eval_logs) == 2
    for e in train_logs:
        assert e['perplexity'] == pytest.approx(math.exp(e['loss']))
        assert e['param_norm'] > 0
        assert e['batch_size'] == trainer.args.per_device_train_batch_size
        assert e['consumed_samples'] == e['step'] * e['batch_size']
        assert e['optimizer/weight_l2'] == pytest.approx(e['param_norm'], rel=1e-5)
        assert e['optimizer/variance_sqrt_abs_max'] == pytest.approx(math.sqrt(e['optimizer/variance_abs_max']))
        assert e['optimizer/momentum_l1'] > 0
        assert {'seconds_per_step', 'samples_per_second', 'tokens_per_second'} <= e.keys()
        assert 'max_memory_allocated_gib' not in e  # CPU run
    for e in eval_logs:
        assert e['eval_perplexity'] == pytest.approx(math.exp(e['eval_loss']))


TOKENS_PER_STEP = 16 * 8  # blocks per optimizer step x max_position_embeddings of the tiny config


def _check_token_counts(log_history: list[dict[str, Any]], first_step: int = 0) -> None:
    train_logs = [e for e in log_history if 'loss' in e and e['step'] > first_step]
    assert train_logs
    for e in log_history:
        assert e['num_input_tokens_seen'] == e['step'] * TOKENS_PER_STEP
    for e in train_logs:
        assert e['tokens_per_second'] * e['seconds_per_step'] == pytest.approx(TOKENS_PER_STEP)
        assert e['tokens_per_second'] == pytest.approx(e['samples_per_second'] * 8)


@pytest.mark.parametrize(
    'batch', [{}, {'per_device_train_batch_size': 4, 'gradient_accumulation_steps': 4}], ids=['plain', 'accumulated']
)
def test_token_counts_follow_from_steps_without_the_trainers_count(
    train_config: dict[str, Any], parse: Parse, batch: dict[str, int]
) -> None:
    train_config.update(max_steps=20, logging_steps=5, eval_strategy='steps', eval_steps=10, **batch)
    trainer = build_trainer(parse(train_config))
    assert trainer.args.include_num_input_tokens_seen == 'no' and not trainer.args.logging_nan_inf_filter
    trainer.train()

    _check_token_counts(trainer.state.log_history)
    assert trainer.state.num_input_tokens_seen == 20 * TOKENS_PER_STEP


def test_token_counts_restart_from_the_checkpoint_step(train_config: dict[str, Any], parse: Parse) -> None:
    out = Path(train_config['output_dir'])
    train_config.update(max_steps=20, logging_steps=5, save_strategy='steps', save_steps=10)
    build_trainer(parse(train_config)).train()
    state_file = out / 'checkpoint-10' / 'trainer_state.json'
    saved = json.loads(state_file.read_text())
    assert saved['num_input_tokens_seen'] == 10 * TOKENS_PER_STEP
    # A checkpoint saved without any token count, as staticlm saved them before it counted tokens itself.
    state_file.write_text(json.dumps({**saved, 'num_input_tokens_seen': 0}))

    resumed = build_trainer(parse(train_config))
    resumed.train(resume_from_checkpoint=str(out / 'checkpoint-10'))
    _check_token_counts(resumed.state.log_history, first_step=10)


def test_token_count_is_exact_when_the_partial_batch_is_dropped(
    train_config: dict[str, Any], parse: Parse, tmp_path: Path
) -> None:
    # 40 blocks in batches of 16 end each epoch with a batch of 8; dataloader_drop_last skips it.
    train_config.update(max_train_samples=40, max_steps=6, dataloader_drop_last=True)
    counted = build_trainer(parse(train_config))
    counted.train()
    train_config.update(output_dir=str(tmp_path / 'read'), include_num_input_tokens_seen='all')
    read = build_trainer(parse(train_config))
    read.train()

    assert counted.state.epoch == 3
    assert counted.state.num_input_tokens_seen == read.state.num_input_tokens_seen == 6 * TOKENS_PER_STEP


def test_the_trainers_own_token_count_replaces_staticlms(train_config: dict[str, Any], parse: Parse) -> None:
    # non_padding leaves out the [PAD] id 0 that the training text holds, so the two counts differ.
    Path(train_config['train_file']).write_text('w0 w1 [PAD] w2 w3\n' * 200)
    train_config.update(max_steps=20, logging_steps=5, include_num_input_tokens_seen='non_padding')
    trainer = build_trainer(parse(train_config))
    trainer.train()

    counted = trainer.state.num_input_tokens_seen
    assert 0 < counted < 20 * TOKENS_PER_STEP
    train_logs = [e for e in trainer.state.log_history if 'loss' in e]
    assert train_logs[-1]['num_input_tokens_seen'] == counted
    assert all(e['tokens_per_second'] * e['seconds_per_step'] < TOKENS_PER_STEP for e in train_logs)


def test_counting_block_tokens_rejects_split_batches(train_config: dict[str, Any], parse: Parse) -> None:
    train_config['accelerator_config'] = {'split_batches': True}
    with pytest.raises(ValueError, match='split_batches'):
        build_trainer(parse(train_config))


def test_counting_block_tokens_needs_blocks_of_one_length(train_config: dict[str, Any], parse: Parse) -> None:
    trainer = build_trainer(parse(train_config))
    assert isinstance(trainer.train_dataset, Dataset)
    texts = Dataset.from_dict({'input_ids': [[5, 6], [5, 6, 7]]})
    for dataset in (texts, trainer.train_dataset.to_list()):
        with pytest.raises(TypeError, match='include_num_input_tokens_seen'):
            type(trainer)(model=trainer.model, args=trainer.args, train_dataset=dataset)


def _nan_from_step(step: int, compute_loss: Callable[..., Any]) -> Callable[..., Any]:
    calls = [0]

    def nan_loss(*args: Any, **kwargs: Any) -> Any:
        calls[0] += 1
        loss = compute_loss(*args, **kwargs)
        return loss * float('nan') if calls[0] >= step else loss

    return nan_loss


def test_a_nan_loss_stops_training_before_the_next_save(train_config: dict[str, Any], parse: Parse) -> None:
    out = Path(train_config['output_dir'])
    train_config.update(max_steps=20, logging_steps=5, save_strategy='steps', save_steps=5)
    trainer = build_trainer(parse(train_config))
    trainer.compute_loss = _nan_from_step(7, trainer.compute_loss)  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match='up to 10 is nan'):
        trainer.train()

    assert trainer.state.log_history[-1]['step'] == 10 and math.isnan(trainer.state.log_history[-1]['loss'])
    assert sorted(p.name for p in out.glob('checkpoint-*')) == ['checkpoint-5']


def test_a_nan_loss_after_the_last_log_stops_before_the_final_model(
    train_config: dict[str, Any], parse: Parse
) -> None:
    # train() saves the final model only after trainer.train() returns.
    train_config.update(max_steps=12, logging_steps=5)
    trainer = build_trainer(parse(train_config))
    trainer.compute_loss = _nan_from_step(12, trainer.compute_loss)  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match='up to 12 is nan'):
        trainer.train()

    assert [e['step'] for e in trainer.state.log_history if 'loss' in e] == [5, 10]
    assert math.isnan(trainer.state.log_history[-1]['train_loss'])


def test_the_nan_filter_logs_through_a_nan_loss(train_config: dict[str, Any], parse: Parse) -> None:
    train_config.update(max_steps=20, logging_steps=5, logging_nan_inf_filter=True)
    trainer = build_trainer(parse(train_config))
    trainer.compute_loss = _nan_from_step(7, trainer.compute_loss)  # type: ignore[method-assign]
    trainer.train()

    assert trainer.state.global_step == 20
    assert all(math.isfinite(e['loss']) for e in trainer.state.log_history if 'loss' in e)


SLOW = 2.0  # seconds; a CPU step of the tiny model takes a few milliseconds, tens under a loaded test run


def _slowed_once(method: Callable[..., Any]) -> Callable[..., Any]:
    calls = [0]

    def slow(*args: Any, **kwargs: Any) -> Any:
        calls[0] += 1
        if calls[0] == 1:
            time.sleep(SLOW)
        return method(*args, **kwargs)

    return slow


def test_throughput_leaves_out_evaluation_and_saving(train_config: dict[str, Any], parse: Parse) -> None:
    # Evaluation at steps 5, 10 and 15, a checkpoint at step 10 (saved after that evaluation), a log every 5 steps.
    # The first evaluation and the first save are slow. Counted, the evaluation would land in steps 6-10 and the
    # save in steps 11-15.
    train_config.update(
        max_steps=15, logging_steps=5, eval_strategy='steps', eval_steps=5, save_strategy='steps', save_steps=10
    )
    trainer = build_trainer(parse(train_config))
    trainer.evaluate = _slowed_once(trainer.evaluate)  # type: ignore[method-assign]
    trainer._save_checkpoint = _slowed_once(trainer._save_checkpoint)  # type: ignore[method-assign]
    trainer.train()

    intervals = [e['seconds_per_step'] for e in trainer.state.log_history if 'loss' in e]
    assert len(intervals) == 3
    assert max(intervals[1:]) < SLOW / 5 / 2


@pytest.mark.parametrize('eval_on_start', [False, True])  # with True, an evaluation runs before the replay
def test_throughput_after_a_resume_leaves_out_the_skipped_data(
    train_config: dict[str, Any], parse: Parse, monkeypatch: pytest.MonkeyPatch, eval_on_start: bool
) -> None:
    out = Path(train_config['output_dir'])
    train_config.update(max_steps=20, logging_steps=5, save_strategy='steps', save_steps=10)
    if eval_on_start:
        train_config.update(eval_strategy='steps', eval_steps=10, eval_on_start=True)
    build_trainer(parse(train_config)).train()

    # A resume skips the batches read before the checkpoint, then reads its first batch before the first step;
    # make that read slow.
    monkeypatch.setattr(Dataset, '__getitems__', _slowed_once(Dataset.__getitems__))
    resumed = build_trainer(parse(train_config))
    resumed.train(resume_from_checkpoint=str(out / 'checkpoint-10'))

    intervals = [e['seconds_per_step'] for e in resumed.state.log_history if 'loss' in e and e['step'] > 10]
    assert len(intervals) == 2
    assert max(intervals) < SLOW / 5 / 2


def test_log_spaced_steps_follow_megatron_llmjp() -> None:
    saved = [step for step in range(12001) if is_log_spaced_save_step(step)]
    assert saved[:12] == [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 20, 30]
    assert saved[17:20] == [90, 100, 200]
    assert saved[-4:] == [9900, 10000, 11000, 12000]


def test_log_spaced_saves_replace_save_steps(train_config: dict[str, Any], parse: Parse) -> None:
    out = Path(train_config['output_dir'])
    train_config.update(max_steps=25, save_strategy='steps', save_steps=7, log_spaced_saves=True)
    build_trainer(parse(train_config)).train()

    steps = sorted(int(p.name.removeprefix('checkpoint-')) for p in out.glob('checkpoint-*'))
    assert steps == [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 20, 25]


def test_log_spaced_saves_need_step_saves(train_config: dict[str, Any], parse: Parse) -> None:
    train_config.update(log_spaced_saves=True, save_strategy='no')
    with pytest.raises(ValueError, match='save_strategy=steps'):
        build_trainer(parse(train_config))


@pytest.mark.parametrize(
    'conflict',
    [
        {'load_best_model_at_end': True},  # the best step is usually not a log-spaced one
        {'metric_for_best_model': 'eval_loss'},
        {'save_total_limit': 2},  # would delete the early, densely spaced checkpoints
    ],
)
def test_log_spaced_saves_reject_options_that_undo_them(
    train_config: dict[str, Any], parse: Parse, conflict: dict[str, Any]
) -> None:
    train_config.update(
        log_spaced_saves=True, save_strategy='steps', eval_strategy='steps', eval_steps=10, save_steps=10, **conflict
    )
    with pytest.raises(ValueError, match='log_spaced_saves'):
        build_trainer(parse(train_config))
