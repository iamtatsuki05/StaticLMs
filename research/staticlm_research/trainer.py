import torch
from torch import nn
from transformers import PreTrainedModel

from staticlm.trainer import StaticLMTrainer
from staticlm_research.schedulers import build_custom_scheduler
from staticlm_research.training_args import ResearchTrainingArguments

INPUT_PREFIX = 'model.input_embedding.'
"""Parameter names of the input layer of a staticlm head model, which `input_lr_multiplier` scales."""


class ResearchTrainer(StaticLMTrainer):
    """`StaticLMTrainer` with `custom_lr_scheduler`, `decay_all_parameters` and `input_lr_multiplier`."""

    args: ResearchTrainingArguments

    def create_optimizer(self, model: PreTrainedModel | None = None) -> torch.optim.Optimizer:
        multiplier = self.args.input_lr_multiplier
        if multiplier is None or self.optimizer is not None:
            return super().create_optimizer(model)
        opt_model = self.model if model is None else model
        assert opt_model is not None
        names = {id(p): name for name, p in opt_model.named_parameters()}
        if not any(name.startswith(INPUT_PREFIX) for name in names.values()):
            raise ValueError(f'input_lr_multiplier: the model has no parameter under {INPUT_PREFIX}')
        optimizer = super().create_optimizer(model)
        # Split each group (decayed, not decayed) before any step, when the optimizer holds no state yet; the
        # scheduler, made after this, scales every group from its own starting rate.
        for group in list(optimizer.param_groups):
            inputs = [p for p in group['params'] if names[id(p)].startswith(INPUT_PREFIX)]
            if not inputs:
                continue
            group['params'] = [p for p in group['params'] if not names[id(p)].startswith(INPUT_PREFIX)]
            optimizer.add_param_group({**group, 'params': inputs, 'lr': group['lr'] * multiplier})
        optimizer.param_groups[:] = [group for group in optimizer.param_groups if group['params']]
        return optimizer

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
