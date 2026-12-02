"""Learning-rate schedules that `transformers` does not provide, selectable by `custom_lr_scheduler`."""

import math
from collections.abc import Callable

from torch.optim import Optimizer
from torch.optim.lr_scheduler import LambdaLR


def get_prelim_cosine_schedule(optimizer: Optimizer, num_warmup_steps: int, num_training_steps: int) -> LambdaLR:
    """Linear warmup multiplied by a cosine that starts at step 0, as in the preliminary experiment.

    The factor at step `s` is `min(1, (s + 1) / warmup) * 0.5 * (1 + cos(pi * min(1, s / total)))`.
    Unlike `transformers`' `cosine`, the cosine does not wait for the warmup to end.

    Args:
        optimizer: Optimizer whose learning rate is scheduled.
        num_warmup_steps: Warmup length. Must be positive.
        num_training_steps: Total number of optimizer steps.

    Returns:
        The scheduler.
    """
    if num_warmup_steps < 1:
        raise ValueError(f'prelim_cosine needs warmup_steps >= 1, got {num_warmup_steps}')

    def factor(step: int) -> float:
        warmup = min(1.0, (step + 1) / num_warmup_steps)
        return warmup * 0.5 * (1.0 + math.cos(math.pi * min(1.0, step / num_training_steps)))

    return LambdaLR(optimizer, factor)


CUSTOM_SCHEDULERS: dict[str, Callable[..., LambdaLR]] = {
    'prelim_cosine': get_prelim_cosine_schedule,
}


def build_custom_scheduler(
    name: str, optimizer: Optimizer, num_warmup_steps: int, num_training_steps: int
) -> LambdaLR:
    """Instantiate a schedule from `CUSTOM_SCHEDULERS`.

    Args:
        name: Registered name.
        optimizer: Optimizer whose learning rate is scheduled.
        num_warmup_steps: Warmup length resolved by `TrainingArguments.get_warmup_steps`.
        num_training_steps: Total number of optimizer steps.

    Returns:
        The scheduler.
    """
    return CUSTOM_SCHEDULERS[name](optimizer, num_warmup_steps=num_warmup_steps, num_training_steps=num_training_steps)
