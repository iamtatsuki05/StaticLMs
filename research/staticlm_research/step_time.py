"""The one definition of a decode step's time on a CPU, which every tool and analysis of the research package reports.

A step's time is the wall time of one call of the decoder that turns the newest token into the next token's scores,
as the program that decodes pays it once per token: ONNX Runtime's `run` and the decoder's own work around it (the
feeds, the attention mask, growing the cache and writing the new position into it) included. Tokenization and the
choice of the next token are left out: they are the same for every model of one vocabulary.

The protocol: sessions of `threads` intra-op threads with ONNX Runtime's other options at their defaults (idle
threads spin, as in a program that runs one model; `session_options`); every decoder runs one pass of the same tokens
from an empty cache in turn, a warm-up round and then `reps` rounds, the order reversed every round (`alternate`); per
range of context, the mean step time of each pass, and the median and the range over passes (`range_medians`). Every
result records `CONDITIONS` beside the thread count.
"""

import statistics
import time
from collections.abc import Callable, Mapping
from typing import Any

import numpy as np

DEFINITION = 'call'
"""The name results record for this definition: one call of the decoder, ids in, scores out."""
CONDITIONS = {
    'step_time': DEFINITION,
    'step_time_span': 'one decoder call: feeds, mask and cache bookkeeping and session.run; no sampling',
    'warmup_rounds': 1,
    'order': 'decoders in turn, the order reversed every round',
    'spinning': 'onnxruntime default',
}
Step = Callable[[np.ndarray, np.ndarray], np.ndarray]
"""A decoder's step: the newest tokens `(B, 1)` and their positions `(B, 1)` in, the next-token scores out."""


def session_options(threads: int, spinning: bool = True) -> Any:
    """ONNX Runtime's session options of every timed session: `threads` intra-op threads, the rest at defaults;
    without `spinning`, idle threads sleep (a tool that alternates sessions call by call, so that one session's waiting
    pool does not take the cores of the next; it records `spinning: off`)."""
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    if not spinning:
        options.add_session_config_entry('session.intra_op.allow_spinning', '0')
    return options


def decode_pass(reset: Callable[[], None], step: Step, ids: np.ndarray) -> list[float]:
    """The time in seconds of each step of `ids` `(B, T)` fed one position at a time after `reset` (`T - 1` steps).

    Raises:
        ValueError: The last scores are not finite.
    """
    positions = [np.full((len(ids), 1), t, dtype=np.int64) for t in range(ids.shape[1] - 1)]
    reset()
    times = []
    for t, position in enumerate(positions):
        start = time.perf_counter()
        scores = step(ids[:, t : t + 1], position)
        times.append(time.perf_counter() - start)
    if not np.isfinite(scores).all():
        raise ValueError('the graph gave a score that is not finite')
    return times


def alternate[K, V, T](items: Mapping[K, V], measure: Callable[[V], T], reps: int) -> dict[K, list[T]]:
    """`reps` measurements of each item after a warm-up round, the items in turn and their order reversed every
    round, so that a drift of the machine falls on all of them alike."""
    results: dict[K, list[T]] = {key: [] for key in items}
    keys = list(items)
    for round_ in range(reps + 1):
        for key in keys if round_ % 2 == 0 else keys[::-1]:
            value = measure(items[key])
            if round_:
                results[key].append(value)
    return results


def range_medians(
    passes: list[list[float]], ranges: Mapping[str, tuple[int, int]]
) -> dict[str, tuple[float, float, float]]:
    """For each range `label: (first, end)` of step indices (the step at index `t` reads a context of `t` tokens):
    the median over passes of the mean step time in milliseconds, and the smallest and largest of those means."""
    out = {}
    for label, (low, high) in ranges.items():
        per_pass = [1000 * statistics.fmean(times[low:high]) for times in passes]
        out[label] = (statistics.median(per_pass), min(per_pass), max(per_pass))
    return out
