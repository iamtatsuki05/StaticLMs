import math
import time
from collections.abc import Mapping
from typing import Any

import torch
from torch import nn
from transformers import Trainer, TrainerCallback, TrainerControl, TrainerState, TrainingArguments
from transformers.trainer_utils import TrainOutput

from staticlm.train.arguments import StaticLMTrainingArguments
from staticlm.train.schedulers import build_custom_scheduler
from staticlm.train.tracking import environment_variables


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


class StepTimer(TrainerCallback):
    """Wall time spent in training steps since the last `take`, leaving out evaluation and checkpoint saving.

    Each step is timed from the end of the previous step (or the end of the evaluation or save that followed it),
    so data loading counts and evaluation does not. The clock starts at the first step of a launch, not at train
    begin, so start-up and, on a resume, replaying the window stream up to the checkpoint do not count.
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


def perplexity(loss: float) -> float:
    try:
        return math.exp(loss)
    except OverflowError:
        return math.inf


class StaticLMTrainer(Trainer):
    """`Trainer` with staticlm's optimizer and schedule options, extra logged metrics and log-spaced saves.

    The extra metrics are added in `log`, before `Trainer.log` copies the values into `state.log_history` and hands
    them to the `report_to` integrations, so every destination gets the same names.

    Args:
        environment: Environment variables set while the trainer is built and while it trains, and restored after
            each. The `report_to` integrations read their settings from them (`staticlm.train.tracking`).
    """

    args: StaticLMTrainingArguments

    def __init__(self, *args: Any, environment: Mapping[str, str] | None = None, **kwargs: Any) -> None:
        self.environment = dict(environment or {})
        with environment_variables(self.environment):
            super().__init__(*args, **kwargs)
        self.step_timer = StepTimer()
        self.add_callback(self.step_timer)
        if self.args.log_spaced_saves:
            self.add_callback(LogSpacedSaveCallback())

    def train(self, *args: Any, **kwargs: Any) -> TrainOutput:
        with environment_variables(self.environment):
            return super().train(*args, **kwargs)

    def get_decay_parameter_names(self, model: nn.Module) -> list[str]:
        if self.args.decay_all_parameters:
            return [name for name, _ in model.named_parameters()]
        return super().get_decay_parameter_names(model)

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
        if 'loss' in logs:
            logs.update(self.training_metrics(logs['loss']))
        if 'eval_loss' in logs:
            logs['eval_perplexity'] = perplexity(logs['eval_loss'])
        super().log(logs, start_time)

    def training_metrics(self, loss: float) -> dict[str, float]:
        """Metrics for one logging interval of training, besides the Trainer's `loss`, `grad_norm` and `learning_rate`.

        Args:
            loss: Mean training loss over the interval.

        Returns:
            `perplexity`, `param_norm` and, if any step ran since the last log, `seconds_per_step`,
            `samples_per_second` and (with `include_num_input_tokens_seen`) `tokens_per_second`. On CUDA also
            `max_memory_allocated_gib`, the peak since the previous log on this process's device.
        """
        assert self.model is not None
        with torch.no_grad():
            norms = torch.stack([p.detach().float().norm() for p in self.model.parameters() if p.requires_grad])
        metrics = {'perplexity': perplexity(loss), 'param_norm': torch.linalg.vector_norm(norms).item()}
        seconds, steps, tokens = self.step_timer.take(self.state)
        if steps and seconds > 0:
            metrics['seconds_per_step'] = seconds / steps
            metrics['samples_per_second'] = steps * self.get_total_train_batch_size(self.args) / seconds
            if self.args.include_num_input_tokens_seen != 'no':
                # num_input_tokens_seen adds up every process's batch, and the tensor-parallel ranks of one
                # data-parallel group read the same batch.
                ranks_per_batch = self.get_tp_size() * self.get_cp_size() * self.get_sp_size()
                metrics['tokens_per_second'] = tokens / ranks_per_batch / seconds
        if self.args.device.type == 'cuda':
            metrics['max_memory_allocated_gib'] = torch.cuda.max_memory_allocated(self.args.device) / 2**30
            torch.cuda.reset_peak_memory_stats(self.args.device)
        return metrics
