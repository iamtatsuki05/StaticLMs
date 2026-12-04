import json
import math
import sys
import threading
import time
from collections.abc import Callable
from itertools import accumulate
from pathlib import Path
from typing import Any

import pytest
import torch
import transformers.trainer
from accelerate import Accelerator
from datasets import Dataset
from torch.overrides import TorchFunctionMode
from transformers import (
    DataCollatorForLanguageModeling,
    PreTrainedTokenizerBase,
    TrainerCallback,
    TrainerState,
    TrainingArguments,
)

import staticlm.trainer
from staticlm import StaticLMConfig, StaticLMForCausalLM
from staticlm.cli.train import build_trainer
from staticlm.models.static_lm.configuration_static_lm import DEFAULT_TEXT_CONFIG
from staticlm.trainer import (
    InputTokenCounter,
    StaticLMTrainer,
    _leaving_out_unpushed,
    attention_record,
    optimizer_state_metrics,
)
from staticlm.training_args import StaticLMTrainingArguments
from tests.cli.conftest import Parse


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
def test_token_counts_add_up_the_batches_without_the_trainers_count(
    train_config: dict[str, Any], parse: Parse, batch: dict[str, int]
) -> None:
    train_config.update(max_steps=20, logging_steps=5, eval_strategy='steps', eval_steps=10, **batch)
    trainer = build_trainer(parse(train_config))
    assert trainer.args.include_num_input_tokens_seen == 'no' and not trainer.args.logging_nan_inf_filter
    trainer.train()

    _check_token_counts(trainer.state.log_history)
    assert trainer.state.num_input_tokens_seen == 20 * TOKENS_PER_STEP


def test_token_counts_continue_from_the_checkpoint(train_config: dict[str, Any], parse: Parse) -> None:
    out = Path(train_config['output_dir'])
    train_config.update(max_steps=20, logging_steps=5, save_strategy='steps', save_steps=10)
    full = build_trainer(parse(train_config))
    full.train()
    state_file = out / 'checkpoint-10' / 'trainer_state.json'
    saved = json.loads(state_file.read_text())
    assert saved['num_input_tokens_seen'] == 10 * TOKENS_PER_STEP

    resumed = build_trainer(parse(train_config))
    resumed.train(resume_from_checkpoint=str(out / 'checkpoint-10'))
    _check_token_counts(resumed.state.log_history, first_step=10)
    counts = [[(e['step'], e['num_input_tokens_seen']) for e in t.state.log_history] for t in (full, resumed)]
    assert counts[1] == counts[0]

    # The resume adds to the checkpoint's count rather than working it out from the step.
    state_file.write_text(json.dumps({**saved, 'num_input_tokens_seen': saved['num_input_tokens_seen'] + 1000}))
    offset = build_trainer(parse(train_config))
    offset.train(resume_from_checkpoint=str(out / 'checkpoint-10'))
    assert offset.state.num_input_tokens_seen == 20 * TOKENS_PER_STEP + 1000


def test_a_partial_batch_counts_its_own_tokens(train_config: dict[str, Any], parse: Parse, tmp_path: Path) -> None:
    # 40 blocks in batches of 16 end each epoch with a batch of 8.
    train_config.update(max_train_samples=40, max_steps=6)
    counted = build_trainer(parse(train_config))
    counted.train()
    train_config.update(output_dir=str(tmp_path / 'read'), include_num_input_tokens_seen='all')
    read = build_trainer(parse(train_config))
    read.train()

    assert counted.state.epoch == 2
    assert counted.state.num_input_tokens_seen == read.state.num_input_tokens_seen == 2 * 40 * 8


class _CounterHostReads(TorchFunctionMode):
    """Count the calls in staticlm.trainer that read a tensor's value on the host, which on a GPU wait for it,
    leaving out the logged metrics (`training_metrics`), which read their values at each log by design."""

    READS = frozenset({'item', 'tolist', 'cpu', 'numpy', '__bool__', '__int__', '__float__', '__index__'})

    def __init__(self) -> None:
        super().__init__()
        self.reads = 0

    def __torch_function__(self, func: Any, types: Any, args: Any = (), kwargs: Any = None) -> Any:
        if getattr(func, '__name__', None) in self.READS:
            frame = sys._getframe(1)
            names = []
            caller = frame.f_code.co_filename
            while frame is not None:
                names.append(frame.f_code.co_name)
                frame = frame.f_back
            if caller == staticlm.trainer.__file__ and 'training_metrics' not in names:
                self.reads += 1
        return func(*args, **(kwargs or {}))


def test_the_token_count_is_read_on_the_host_only_to_log_and_save(train_config: dict[str, Any], parse: Parse) -> None:
    train_config.update(
        max_steps=4,
        logging_steps=2,
        save_strategy='steps',
        save_steps=2,
        gradient_accumulation_steps=2,
        per_device_train_batch_size=8,
    )
    trainer = build_trainer(parse(train_config))
    spy = _CounterHostReads()
    with spy:
        trainer.train()

    logs = [e for e in trainer.state.log_history if 'loss' in e or 'train_loss' in e]
    assert len(logs) == 3
    assert spy.reads == len(logs) + 2  # checkpoint-2 and checkpoint-4
    assert trainer.state.num_input_tokens_seen == 4 * TOKENS_PER_STEP


def test_a_checkpoint_holds_the_tokens_of_its_steps(train_config: dict[str, Any], parse: Parse) -> None:
    train_config.update(max_steps=6, logging_steps=4, save_strategy='steps', save_steps=3)
    build_trainer(parse(train_config)).train()

    saved = json.loads((Path(train_config['output_dir']) / 'checkpoint-3' / 'trainer_state.json').read_text())
    assert saved['num_input_tokens_seen'] == 3 * TOKENS_PER_STEP


def test_a_checkpoint_saved_within_a_step_leaves_out_its_micro_batches(
    train_config: dict[str, Any], parse: Parse
) -> None:
    # enable_jit_checkpoint saves before the optimizer step, after the step's micro-batches were read.
    train_config.update(max_steps=3, gradient_accumulation_steps=2, per_device_train_batch_size=8)
    trainer = build_trainer(parse(train_config))
    saved = []

    class SaveBeforeTheOptimizerStep(TrainerCallback):
        def on_pre_optimizer_step(self, args: Any, state: TrainerState, control: Any, **kwargs: Any) -> None:
            if state.global_step == 2:
                assert trainer.model is not None
                trainer._save_checkpoint(trainer.model, trial=None)
                saved.append(state.num_input_tokens_seen)

    trainer.add_callback(SaveBeforeTheOptimizerStep())
    trainer.train()

    assert saved == [2 * TOKENS_PER_STEP]
    assert trainer.state.num_input_tokens_seen == 3 * TOKENS_PER_STEP


def test_a_retry_with_a_smaller_batch_counts_only_its_own_tokens(train_config: dict[str, Any], parse: Parse) -> None:
    # auto_find_batch_size shrinks the batch and trains again from the start after an out-of-memory error.
    train_config.update(max_steps=4, logging_steps=10, auto_find_batch_size=True)
    trainer = build_trainer(parse(train_config))
    compute_loss, calls = trainer.compute_loss, [0]

    def out_of_memory_once(*args: Any, **kwargs: Any) -> Any:
        calls[0] += 1
        if calls[0] == 3:
            raise RuntimeError("DefaultCPUAllocator: can't allocate memory")
        return compute_loss(*args, **kwargs)

    trainer.compute_loss = out_of_memory_once  # type: ignore[method-assign]
    trainer.train()

    assert trainer._train_batch_size == 14  # accelerate takes 90% of the batch
    assert trainer.state.num_input_tokens_seen == 4 * 14 * 8


def test_a_float_attention_mask_is_counted() -> None:
    counter = InputTokenCounter()
    counter.add(
        {'input_ids': torch.ones(2, 3, dtype=torch.long), 'attention_mask': torch.tensor([[1.0, 1, 0], [1, 0, 0]])}
    )
    counter.on_optimizer_step(None, TrainerState(), None)  # type: ignore[arg-type]
    state = TrainerState()
    counter.read(state, Accelerator(cpu=True), readers_per_batch=1)
    assert state.num_input_tokens_seen == 3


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


def test_a_dataset_of_texts_of_any_length_is_counted_without_its_padding(
    train_config: dict[str, Any], parse: Parse, tmp_path: Path
) -> None:
    trainer = build_trainer(parse(train_config))
    tokenizer = trainer.processing_class
    assert isinstance(tokenizer, PreTrainedTokenizerBase)
    texts = [' '.join(f'w{i % 30}' for i in range(n)) for n in (3, 1, 6, 4, 2, 5, 6, 1, 3)]
    rows = tokenizer(texts)  # [CLS] and [SEP] around each, input_ids and attention_mask of any length
    dataset = Dataset.from_dict(dict(rows))
    args = StaticLMTrainingArguments(
        output_dir=str(tmp_path / 'texts'), per_device_train_batch_size=4, max_steps=3, logging_steps=1, use_cpu=True
    )
    pad = DataCollatorForLanguageModeling(tokenizer, mlm=False)
    batches = []

    def collator(examples: list[dict[str, Any]]) -> dict[str, Any]:
        batches.append(pad(examples))
        return batches[-1]

    texts_trainer = StaticLMTrainer(model=trainer.model, args=args, train_dataset=dataset, data_collator=collator)
    texts_trainer.train()

    # Batches of 4, 4 and 1 texts, each padded to its longest text; the padding is not counted.
    assert [b['input_ids'].shape[0] for b in batches] == [4, 4, 1]
    assert sum(b['input_ids'].numel() for b in batches) > sum(len(ids) for ids in rows['input_ids'])
    expected = list(accumulate(int(b['attention_mask'].sum()) for b in batches))
    assert [e['num_input_tokens_seen'] for e in texts_trainer.state.log_history if 'loss' in e] == expected
    assert texts_trainer.state.num_input_tokens_seen == sum(len(ids) for ids in rows['input_ids'])


def test_the_trainer_needs_staticlm_training_arguments(
    train_config: dict[str, Any], parse: Parse, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = build_trainer(parse(train_config)).model
    monkeypatch.chdir(tmp_path)  # the default arguments' output_dir, which the Trainer makes
    with pytest.raises(ValueError, match='StaticLMTrainingArguments'):
        StaticLMTrainer(model=model, args=TrainingArguments(output_dir=train_config['output_dir']))
    assert isinstance(StaticLMTrainer(model=model).args, StaticLMTrainingArguments)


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


def test_pushes_from_two_threads_leave_the_trainers_hub_api_as_it_was() -> None:
    original = transformers.trainer.hf_api
    first_in, first_may_leave, first_left, second_in = (threading.Event() for _ in range(4))

    def first() -> None:
        with _leaving_out_unpushed(lambda repo_id, token: False):
            first_in.set()
            first_may_leave.wait()
        first_left.set()

    def second() -> None:
        with _leaving_out_unpushed(lambda repo_id, token: False):
            second_in.set()
            first_left.wait()

    threads = [threading.Thread(target=first), threading.Thread(target=second)]
    threads[0].start()
    first_in.wait()
    threads[1].start()
    # Without the lock the second push starts within the first, which then ends first: the order in which the
    # second would put back the first one's replacement. With it, the second waits, and the wait times out.
    second_in.wait(timeout=2)
    first_may_leave.set()
    for thread in threads:
        thread.join()

    assert transformers.trainer.hf_api is original


def test_a_run_records_its_attention_in_the_log_and_in_wandb(
    train_config: dict[str, Any],
    parse: Parse,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    import wandb

    monkeypatch.setenv('WANDB_MODE', 'offline')
    monkeypatch.setenv('WANDB_DIR', str(tmp_path))
    monkeypatch.setenv('WANDB_SILENT', 'true')
    train_config.update(max_steps=1, report_to='wandb', run_name='attention')
    trainer = build_trainer(parse(train_config))

    with caplog.at_level('INFO', logger='staticlm.trainer'):
        trainer.train()
    recorded = dict(wandb.run.config).get('staticlm_attention') if wandb.run is not None else None
    wandb.finish()

    expected = {'attn_implementation': 'sdpa', 'full_blocks_without_mask': True}
    assert recorded == expected
    assert f'attention: {expected}' in caplog.text


def test_an_eager_run_records_that_full_blocks_keep_the_mask() -> None:
    config = StaticLMConfig(vocab_size=11, embedding_size=4, text_config=DEFAULT_TEXT_CONFIG | {'n_embd': 8})
    config._attn_implementation = 'eager'
    model = StaticLMForCausalLM(config, torch.randn(11, 4))

    assert attention_record(model) == {'attn_implementation': 'eager', 'full_blocks_without_mask': False}


def test_a_training_step_returns_no_logits_while_evaluation_keeps_them(
    train_config: dict[str, Any], parse: Parse
) -> None:
    train_config.update(max_steps=2)
    trainer = build_trainer(parse(train_config))
    model = trainer.model
    assert model is not None
    asked: list[bool] = []
    model.register_forward_pre_hook(
        lambda module, args, kwargs: asked.append(kwargs.get('return_logits', True)), with_kwargs=True
    )
    trainer.train()

    assert asked == [False, False]
    batch = trainer._prepare_inputs(next(iter(trainer.get_train_dataloader())))
    loss, logits, _ = trainer.prediction_step(model.eval(), batch, prediction_loss_only=False)
    assert loss is not None and logits is not None


def test_label_smoothing_keeps_the_logits_it_reads(train_config: dict[str, Any], parse: Parse) -> None:
    train_config.update(max_steps=1, label_smoothing_factor=0.1)
    trainer = build_trainer(parse(train_config))
    model = trainer.model
    assert model is not None
    asked: list[bool] = []
    model.register_forward_pre_hook(
        lambda module, args, kwargs: asked.append(kwargs.get('return_logits', True)), with_kwargs=True
    )
    trainer.train()

    assert asked == [True]
    assert math.isfinite(trainer.state.log_history[-1]['train_loss'])
