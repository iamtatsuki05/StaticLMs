import math
import time
from collections.abc import Callable
from typing import Any

import torch
from datasets import Dataset, List
from torch import nn
from transformers import PreTrainedModel, Trainer, TrainerCallback, TrainerControl, TrainerState, TrainingArguments
from transformers.trainer_pt_utils import AcceleratorConfig

from staticlm.data.packing import SEQ_LENGTHS, mean_row_length
from staticlm.train.arguments import StaticLMTrainingArguments
from staticlm.train.optimizers import ChainedOptimizer, build_muon_optimizer
from staticlm.train.schedulers import build_custom_scheduler


def is_log_spaced_save_step(step: int) -> bool:
    """Checkpoint steps of llm-jp's Megatron-LM: 1-9, then every 10 to 90, every 100 to 9,900, then every 1,000."""
    if step < 1:
        return False
    if step < 10:
        return True
    if step < 100:
        return step % 10 == 0
    if step < 10000:
        return step % 100 == 0
    return step % 1000 == 0


class LogSpacedSaveCallback(TrainerCallback):
    """Replace the `save_steps` rule with `is_log_spaced_save_step`, keeping the save at the last step."""

    def on_step_end(
        self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs: Any
    ) -> None:
        control.should_save = is_log_spaced_save_step(state.global_step) or state.global_step >= state.max_steps


class BlockTokenCounter(TrainerCallback):
    """Keep `state.num_input_tokens_seen` at optimizer steps x blocks per step x tokens per block.

    Every training block has the same length, so the count follows from the step without reading the batch. The
    Trainer's own count (`include_num_input_tokens_seen`) calls `.item()` at every step, which waits for the GPU.
    Counted from the step, a resume restarts from the checkpoint's step, and the tensor-parallel ranks that share
    a batch count it once.

    The count assumes that every batch is full. The last batch of an epoch holds the blocks left over and is counted
    as a full batch, unless `dataloader_drop_last` drops it, which makes the count exact.

    Args:
        tokens_per_step: Input tokens of one optimizer step over all data-parallel processes. Asked at every step,
            because `auto_find_batch_size` can halve the batch. Packed rows differ in length, so for them it takes
            the mean length of the training rows: an estimate at each step whose errors cancel over an epoch.
    """

    def __init__(self, tokens_per_step: Callable[[], float]) -> None:
        self.tokens_per_step = tokens_per_step

    def _count(self, state: TrainerState) -> None:
        state.num_input_tokens_seen = round(state.global_step * self.tokens_per_step())

    def on_train_begin(
        self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs: Any
    ) -> None:
        self._count(state)

    def on_step_end(
        self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs: Any
    ) -> None:
        self._count(state)


class StepTimer(TrainerCallback):
    """Wall time spent in training steps since the last `take`, leaving out evaluation and checkpoint saving.

    Each step is timed from the end of the previous step (or the end of the evaluation or save that followed it),
    so data loading counts and evaluation does not. The clock starts at the first step of a launch, not at train
    begin, so start-up and, on a resume, skipping the blocks read before the checkpoint do not count.
    """

    def __init__(self) -> None:
        self._last: float | None = None
        self._seconds = 0.0
        self._steps = 0
        self._tokens = 0

    def on_train_begin(
        self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs: Any
    ) -> None:
        self._last = None
        self._seconds, self._steps, self._tokens = 0.0, 0, state.num_input_tokens_seen

    def on_step_begin(
        self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs: Any
    ) -> None:
        if self._last is None:
            self._last = time.perf_counter()

    def on_evaluate(
        self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs: Any
    ) -> None:
        self._restart()

    def on_save(self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs: Any) -> None:
        self._restart()

    def _restart(self) -> None:
        # Before the first step (eval_on_start) the clock must stay off: a resume replays data after this.
        if self._last is not None:
            self._last = time.perf_counter()

    def on_step_end(
        self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs: Any
    ) -> None:
        now = time.perf_counter()
        assert self._last is not None  # set by on_step_begin
        self._seconds += now - self._last
        self._steps += 1
        self._last = now

    def take(self, state: TrainerState) -> tuple[float, int, int]:
        """Return `(seconds, steps, input tokens)` since the previous call and start a new interval."""
        interval = (self._seconds, self._steps, state.num_input_tokens_seen - self._tokens)
        self._seconds, self._steps, self._tokens = 0.0, 0, state.num_input_tokens_seen
        return interval


def _norms(prefix: str, values: list[torch.Tensor]) -> dict[str, float]:
    values = [v.detach().float() for v in values if v.numel()]
    if not values:
        return {}
    return {
        f'{prefix}_l2': torch.stack([v.square().sum() for v in values]).sum().sqrt().item(),
        f'{prefix}_l1': torch.stack([v.abs().sum() for v in values]).sum().item(),
        f'{prefix}_abs_max': torch.stack([v.abs().max() for v in values]).max().item(),
    }


def optimizer_state_metrics(optimizer: torch.optim.Optimizer) -> dict[str, float]:
    """L2 norm, L1 norm and largest absolute entry of the optimizer's state and of the weights it updates.

    Returns:
        For parameters with Adam state (`exp_avg`, `exp_avg_sq`):
        `optimizer/{variance,variance_sqrt,momentum,weight}_{l2,l1,abs_max}`, the values llm-jp Megatron-LM logs.
        For parameters with a Muon momentum buffer: `optimizer/muon_{momentum,weight}_{l2,l1,abs_max}`. Parameters
        without state (before the first step, or under another optimizer) are left out.
    """
    # accelerate's wrapper hides the members of a ChainedOptimizer.
    optimizer = getattr(optimizer, 'optimizer', optimizer)
    members = optimizer.optimizers.values() if isinstance(optimizer, ChainedOptimizer) else [optimizer]
    names = ('variance', 'variance_sqrt', 'momentum', 'weight', 'muon_momentum', 'muon_weight')
    tensors: dict[str, list[torch.Tensor]] = {name: [] for name in names}
    for member in members:
        for group in member.param_groups:
            for param in group['params']:
                state = member.state.get(param, {})
                if 'exp_avg' in state and 'exp_avg_sq' in state:
                    tensors['variance'].append(state['exp_avg_sq'])
                    tensors['variance_sqrt'].append(state['exp_avg_sq'].detach().float().sqrt())
                    tensors['momentum'].append(state['exp_avg'])
                    tensors['weight'].append(param)
                elif isinstance(member, torch.optim.Muon) and 'momentum_buffer' in state:
                    tensors['muon_momentum'].append(state['momentum_buffer'])
                    tensors['muon_weight'].append(param)
    metrics = {}
    for name, values in tensors.items():
        metrics.update(_norms(f'optimizer/{name}', values))
    return metrics


def perplexity(loss: float) -> float:
    try:
        return math.exp(loss)
    except OverflowError:
        return math.inf


class StaticLMTrainer(Trainer):
    """`Trainer` with staticlm's optimizer and schedule options, extra logged metrics and log-spaced saves.

    The extra metrics are added in `log`, before `Trainer.log` copies the values into `state.log_history` and hands
    them to the `report_to` integrations, so every destination gets the same names. Every log also gets
    `num_input_tokens_seen`, counted by `BlockTokenCounter` unless `include_num_input_tokens_seen` turns on the
    Trainer's own count. `log` raises once a logged training loss (`loss` or `train_loss`) is NaN or infinite.
    """

    args: StaticLMTrainingArguments

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        features = getattr(self.train_dataset, 'features', None) or {}
        packed = SEQ_LENGTHS in features
        if packed and self.args.include_num_input_tokens_seen == 'non_padding':
            # The Trainer would add up the packed collators' 4D attention mask.
            raise ValueError(
                "include_num_input_tokens_seen='non_padding' cannot count packed rows; leave it at 'no' to count "
                "their tokens from their mean length, or set 'all' to count the padding too"
            )
        if self.args.include_num_input_tokens_seen == 'no':
            input_ids = features.get('input_ids')
            if not packed and (not isinstance(input_ids, List) or input_ids.length < 1):
                raise TypeError(
                    'staticlm counts input tokens as blocks x block_size, which needs a datasets dataset whose '
                    f'input_ids feature has one length, as staticlm.data.language_modeling makes it; got {input_ids!r}. '
                    'Set include_num_input_tokens_seen to count them from the batches'
                )
            assert isinstance(self.args.accelerator_config, AcceleratorConfig)  # resolved by __post_init__
            if self.args.accelerator_config.split_batches:
                # The Trainer's total train batch size then counts every process's share as a whole batch.
                raise ValueError(
                    'staticlm counts input tokens from the total train batch size, which split_batches makes too '
                    'large; set include_num_input_tokens_seen to count them from the batches'
                )
            assert isinstance(self.train_dataset, Dataset) or not packed  # packing refuses streaming
            tokens_per_block = mean_row_length(self.train_dataset) if packed else input_ids.length
            # Added before the timer and the run records, which read the count in the same events.
            self.add_callback(BlockTokenCounter(lambda: self.get_total_train_batch_size(self.args) * tokens_per_block))
        self.step_timer = StepTimer()
        self.add_callback(self.step_timer)
        if self.args.log_spaced_saves:
            self.add_callback(LogSpacedSaveCallback())

    def get_decay_parameter_names(self, model: nn.Module) -> list[str]:
        if self.args.decay_all_parameters:
            return [name for name, _ in model.named_parameters()]
        return super().get_decay_parameter_names(model)

    def create_optimizer(self, model: PreTrainedModel | None = None) -> torch.optim.Optimizer:
        if not self.args.use_muon or self.optimizer is not None:
            return super().create_optimizer(model)
        opt_model = self.model if model is None else model
        assert opt_model is not None
        other_cls, other_kwargs = self.get_optimizer_cls_and_kwargs(self.args)
        self.optimizer = build_muon_optimizer(
            opt_model,
            other_cls,
            other_kwargs,
            self.get_decay_parameter_names(opt_model),
            self.args.weight_decay,
            self.args.muon_learning_rate,
            self.args.muon_momentum,
        )
        return self.optimizer

    def create_scheduler(
        self, num_training_steps: int, optimizer: torch.optim.Optimizer | None = None
    ) -> torch.optim.lr_scheduler.LRScheduler:
        name = self.args.custom_lr_scheduler
        if self.lr_scheduler is not None or name is None:
            return super().create_scheduler(num_training_steps, optimizer)
        optimizer = optimizer if optimizer is not None else self.optimizer
        if optimizer is None:
            raise RuntimeError('create the optimizer before the scheduler')
        scheduler = build_custom_scheduler(
            name, optimizer, self.args.get_warmup_steps(num_training_steps), num_training_steps
        )
        self.lr_scheduler = scheduler
        self._created_lr_scheduler = True
        return scheduler

    def log(self, logs: dict[str, float], start_time: float | None = None) -> None:
        logs['num_input_tokens_seen'] = self.state.num_input_tokens_seen
        if 'loss' in logs:
            logs.update(self.training_metrics(logs['loss']))
        if 'learning_rate' in logs and self.args.use_muon and self.optimizer is not None:
            # The Trainer reports the first group's rate for the step it just took; one schedule factor scales
            # every group, so Muon's rate for that step follows from the two peak rates.
            first, muon = self.optimizer.param_groups[0], self.optimizer.param_groups[-1]
            # reduce_lr_on_plateau keeps no initial_lr; the metric is then left out.
            if first.get('initial_lr') and 'initial_lr' in muon:
                logs['muon_learning_rate'] = logs['learning_rate'] * muon['initial_lr'] / first['initial_lr']
        if 'eval_loss' in logs:
            logs['eval_perplexity'] = perplexity(logs['eval_loss'])
        super().log(logs, start_time)
        # train_loss, logged after the last step, covers the steps after the last logging step.
        loss = logs.get('loss', logs.get('train_loss'))
        if loss is not None and not math.isfinite(loss):
            # Without fp16's loss scaler, a non-finite loss has already made the weights non-finite, and the run
            # would go on saving such checkpoints over the good ones (save_total_limit) until max_steps.
            raise RuntimeError(
                f'the training loss averaged over the steps up to {self.state.global_step} is {loss}; '
                'resume from an earlier checkpoint, or set logging_nan_inf_filter: true to log such steps as the '
                'average of the others and keep training'
            )

    def training_metrics(self, loss: float) -> dict[str, float]:
        """Metrics for one logging interval of training, besides the Trainer's `loss`, `grad_norm` and `learning_rate`.

        Args:
            loss: Mean training loss over the interval.

        Returns:
            `perplexity`, `param_norm` and, if any step ran since the last log, `seconds_per_step`,
            `samples_per_second` and `tokens_per_second`. On CUDA also
            `max_memory_allocated_gib`, the peak since the previous log on this process's device. With an Adam
            or Muon optimizer also the values of `optimizer_state_metrics`, which `log` completes under `use_muon` with
            `muon_learning_rate` (the Trainer's `learning_rate` is then the other optimizer's). `batch_size` and `consumed_samples` count
            blocks over all data-parallel processes.
        """
        assert self.model is not None
        with torch.no_grad():
            norms = torch.stack([p.detach().float().norm() for p in self.model.parameters() if p.requires_grad])
        batch_size = self.get_total_train_batch_size(self.args)
        metrics = {
            'perplexity': perplexity(loss),
            'param_norm': torch.linalg.vector_norm(norms).item(),
            'batch_size': batch_size,
            'consumed_samples': self.state.global_step * batch_size,
        }
        if self.optimizer is not None:
            with torch.no_grad():
                metrics.update(optimizer_state_metrics(self.optimizer))
        seconds, steps, tokens = self.step_timer.take(self.state)
        if steps and seconds > 0:
            metrics['seconds_per_step'] = seconds / steps
            metrics['samples_per_second'] = steps * batch_size / seconds
            if self.args.include_num_input_tokens_seen != 'no':
                # The Trainer's count adds up every process's batch, and the tensor-parallel ranks of one
                # data-parallel group read the same batch.
                tokens //= self.get_tp_size() * self.get_cp_size() * self.get_sp_size()
            metrics['tokens_per_second'] = tokens / seconds
        if self.args.device.type == 'cuda':
            metrics['max_memory_allocated_gib'] = torch.cuda.max_memory_allocated(self.args.device) / 2**30
            torch.cuda.reset_peak_memory_stats(self.args.device)
        return metrics
