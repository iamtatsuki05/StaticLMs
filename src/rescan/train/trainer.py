import torch
from torch import nn
from transformers import Trainer

from rescan.train.arguments import ReScanTrainingArguments
from rescan.train.schedulers import build_custom_scheduler


class ReScanTrainer(Trainer):
    """`Trainer` that honours `ReScanTrainingArguments.decay_all_parameters` and custom schedules."""

    args: ReScanTrainingArguments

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
