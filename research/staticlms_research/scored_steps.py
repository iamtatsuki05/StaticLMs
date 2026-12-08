"""The steps at which a run scores its in-training downstream suite, without lm-evaluation-harness, so that the
grids (`staticlms_research.scaling`) can choose them where the `downstream` extra is not installed."""


def doubling_steps(first: int, last: int) -> set[int]:
    """`first`, then each step about 1.41 times the one before (`first` x 2^(k/2), rounded), below `last`, and `last`:
    points evenly spaced on a log axis of tokens, at the same steps in every run that starts from the same `first`."""
    steps, k = {last}, 0
    while (step := round(first * 2 ** (k / 2))) < last:
        steps.add(step)
        k += 1
    return steps


FIRST_SCORED_STEP = 64
"""The first step of the doubling grid every run's in-training scores fall on (`doubling_steps`)."""


def first_step_for(
    total_steps: int,
    train_seconds: float,
    share: float = 0.03,
    point_seconds: float = 21.0,
    setup_seconds: float = 40.0,
    floor: int = 2,
) -> int:
    """The `downstream_eval_first_step` of a run of `total_steps` that trains for `train_seconds`: the earliest step
    of the grid `FIRST_SCORED_STEP` x 2^j whose `doubling_steps` cost at most `share` of the training time, at
    `point_seconds` a point and `setup_seconds` once (lm_eval's task index, the first loading of the datasets), and
    never fewer than `floor` points. Starting from a power-of-two multiple keeps every run's points on the same steps.
    The defaults are `training_wide` on an A100 at S2 (job 83226: 20.9-22.1 s a point, the first 62 s)."""
    budget = max(floor, int((share * train_seconds - setup_seconds) // point_seconds))
    first = FIRST_SCORED_STEP
    while len(doubling_steps(first, total_steps)) > budget and first < total_steps:
        first *= 2
    return min(first, total_steps)
