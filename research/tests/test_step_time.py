"""The one definition of a decode step's time (`staticlms_research.step_time`) and the tools that report it."""

import time
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pytest

from staticlms_research.step_time import alternate, range_medians

if TYPE_CHECKING:
    from staticlms.backend.onnx import OnnxBackend

BOOKKEEPING = 0.003
"""Seconds a fake decoder spends around its session's run, as a runner that builds masks and grows its cache."""


class Bookkeeping:
    """A decoder whose session returns at once and whose own work around it takes `BOOKKEEPING`."""

    def __init__(self) -> None:
        self.session = SimpleNamespace(times=[])

    def reset(self) -> None:
        pass

    def logits(self, input_ids: np.ndarray, position_ids: Any = None) -> np.ndarray:
        time.sleep(BOOKKEEPING)
        self.session.times.append(0.0)
        return np.zeros((len(input_ids), 3), dtype=np.float32)


def test_every_tool_times_the_whole_call_of_the_decoder(monkeypatch: pytest.MonkeyPatch) -> None:
    for module in ('onnx', 'onnxruntime', 'onnxscript'):  # the onnx extra
        pytest.importorskip(module)
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / 'tools'))
    from mixer_step_onnx import one_pass

    from staticlms_research.analyses import backend_pass

    ids = np.zeros((1, 6), dtype=np.int64)

    for times in (
        one_pass(Bookkeeping(), ids, True),
        one_pass(Bookkeeping(), ids, False),
        backend_pass(cast('OnnxBackend', Bookkeeping()), ids),
    ):
        assert len(times) == 5 and min(times) >= BOOKKEEPING


def test_the_order_is_reversed_every_round_after_a_warm_up() -> None:
    seen: list[str] = []

    def measure(item: str) -> int:
        seen.append(item)
        return len(seen)

    results = alternate({'a': 'a', 'b': 'b', 'c': 'c'}, measure, 2)

    assert ''.join(seen) == 'abccbaabc'
    assert results == {'a': [6, 7], 'b': [5, 8], 'c': [4, 9]}


def test_a_range_reports_the_median_of_the_passes_means_and_their_extremes() -> None:
    passes = [[0.001, 0.002, 0.004], [0.003, 0.004, 0.004], [0.002, 0.003, 0.010]]

    medians = range_medians(passes, {'ctx1-1': (1, 2), 'ctx1-2': (1, 3)})

    assert medians['ctx1-1'] == pytest.approx((3.0, 2.0, 4.0))
    assert medians['ctx1-2'] == pytest.approx((4.0, 3.0, 6.5))
