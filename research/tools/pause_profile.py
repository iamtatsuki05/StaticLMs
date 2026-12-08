"""Where the wall time of a training run goes: `python research/tools/pause_profile.py OUT.json -- TRAIN_ARGS...`.

Runs `python -m staticlms_research.train TRAIN_ARGS` in this process with a clock on every phase the Trainer runs
outside its steps (evaluation, the downstream scores, checkpoint saves, logging) and on the waits for a batch inside
them, samples the GPU's utilisation every 200 ms with `nvidia-smi` when there is one, and writes a summary to OUT.json:
the wall time of each phase, the steps' time before and after the first `--warmup_steps` steps (compilation), the
share of step time spent waiting for a batch, and the GPU utilisation over the steps.
"""

import json
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

from transformers import TrainerCallback, TrainerControl, TrainerState, TrainingArguments

from staticlms_research import input_variants
from staticlms_research.train import build_trainer, parse_arguments

WARMUP_STEPS = 50
"""Steps counted as warm-up (compilation, the first batches) and left out of the steady numbers."""


class PhaseClock(TrainerCallback):
    """The wall time of every step, by step, from the end of the previous step or phase."""

    def __init__(self) -> None:
        self.steps: list[tuple[int, float, float]] = []  # (step, end time, seconds)
        self.last: float | None = None

    def on_step_begin(self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **_: Any) -> None:
        if self.last is None:
            self.last = time.perf_counter()

    def on_step_end(self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **_: Any) -> None:
        now = time.perf_counter()
        assert self.last is not None
        self.steps.append((state.global_step, now, now - self.last))
        self.last = now

    def restart(self) -> None:
        if self.last is not None:
            self.last = time.perf_counter()


def timed(owner: Any, name: str, totals: dict[str, list[float]], clock: PhaseClock) -> None:
    """Wrap `owner.<name>` so that each call's wall time is added to `totals[name]` and kept out of the steps."""
    original = getattr(owner, name)

    def wrapper(*args: Any, **kwargs: Any) -> Any:
        start = time.perf_counter()
        try:
            return original(*args, **kwargs)
        finally:
            totals.setdefault(name, []).append(time.perf_counter() - start)
            clock.restart()

    setattr(owner, name, wrapper)


def sample_gpu(samples: list[tuple[float, float]], stop: threading.Event) -> None:
    command = ['nvidia-smi', '--query-gpu=utilization.gpu', '--format=csv,noheader,nounits', '-lms', '200', '-i', '0']
    try:
        process = subprocess.Popen(command, stdout=subprocess.PIPE, text=True)
    except OSError:
        return
    assert process.stdout is not None
    for line in process.stdout:
        samples.append((time.perf_counter(), float(line.strip() or 'nan')))
        if stop.is_set():
            break
    process.terminate()


def main() -> None:
    out, rest = Path(sys.argv[1]), sys.argv[sys.argv.index('--') + 1 :]
    input_variants.register()
    trainer = build_trainer(parse_arguments(rest))
    clock = PhaseClock()
    totals: dict[str, list[float]] = {}
    trainer.add_callback(clock)
    for name in ('evaluate', '_save_checkpoint', 'log'):
        timed(trainer, name, totals, clock)
    for callback in trainer.callback_handler.callbacks:
        if type(callback).__name__ == 'DownstreamEvalCallback':
            timed(callback, 'on_evaluate', totals, clock)
    samples: list[tuple[float, float]] = []
    stop = threading.Event()
    threading.Thread(target=sample_gpu, args=(samples, stop), daemon=True).start()
    start = time.perf_counter()
    trainer.train()
    wall = time.perf_counter() - start
    stop.set()
    steady = [seconds for step, _, seconds in clock.steps if step > WARMUP_STEPS]
    warm = [seconds for step, _, seconds in clock.steps if step <= WARMUP_STEPS]
    per_step = statistics.median(steady) if steady else float('nan')
    first_steady = next((end - seconds for step, end, seconds in clock.steps if step > WARMUP_STEPS), None)
    utilisation = [value for at, value in samples if first_steady is not None and at >= first_steady]
    # Samples taken inside the steady steps alone, without the evaluations, saves and logs between them.
    windows = sorted((end - seconds, end) for step, end, seconds in clock.steps if step > WARMUP_STEPS)
    in_steps, index = [], 0
    for at, value in sorted(samples):
        while index < len(windows) and windows[index][1] < at:
            index += 1
        if index < len(windows) and windows[index][0] <= at:
            in_steps.append(value)
    logs = [entry for entry in trainer.state.log_history if 'data_wait_share' in entry]
    steady_logs = [entry for entry in logs if entry['step'] > WARMUP_STEPS]
    summary = {
        'wall_seconds': wall,
        'steps': len(clock.steps),
        'step_seconds_median_steady': per_step,
        'step_seconds_total': sum(seconds for *_, seconds in clock.steps),
        'warmup_excess_seconds': sum(warm) - per_step * len(warm),
        'phases_seconds': {name: sum(values) for name, values in totals.items()},
        'phases_calls': {name: len(values) for name, values in totals.items()},
        'data_wait_share_steady': (
            sum(e['data_wait_share'] * e['seconds_per_step'] for e in steady_logs)
            / max(sum(e['seconds_per_step'] for e in steady_logs), 1e-9)
        ),
        'tokens_per_second_steady_median': statistics.median(e['tokens_per_second'] for e in steady_logs)
        if steady_logs
        else None,
        'gpu_utilisation_mean_steady': sum(utilisation) / len(utilisation) if utilisation else None,
        'gpu_utilisation_samples': len(utilisation),
        'gpu_utilisation_mean_in_steady_steps': sum(in_steps) / len(in_steps) if in_steps else None,
        'gpu_utilisation_samples_in_steps': len(in_steps),
    }
    out.write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
