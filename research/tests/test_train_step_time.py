"""`research/tools/train_step_time.py`, on the CPU with torch.cuda's memory counters stood in for."""

import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch


class Model(torch.nn.Module):
    """A model whose every call is recorded, and whose step reaches a peak of memory set by the test."""

    def __init__(self, events: list[str]) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(2))
        self.events = events

    def forward(self, ids: torch.Tensor, labels: torch.Tensor, return_logits: bool) -> SimpleNamespace:
        assert not return_logits
        self.events.append('step')
        return SimpleNamespace(loss=(self.weight**2).sum())


def test_the_peak_memory_counts_the_timed_steps_alone(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / 'tools'))
    sys.modules.pop('train_step_time', None)
    import train_step_time

    events: list[str] = []
    monkeypatch.setattr(torch, 'compile', lambda model: model)
    monkeypatch.setattr(torch.cuda, 'synchronize', lambda: None)
    monkeypatch.setattr(torch.cuda, 'reset_peak_memory_stats', lambda: events.append('reset'))
    monkeypatch.setattr(torch.cuda, 'max_memory_allocated', lambda: 0)
    monkeypatch.setattr(train_step_time, 'BATCH', 2)
    monkeypatch.setattr(train_step_time, 'BLOCK', 4)
    model: Any = Model(events)

    times, _, first = train_step_time.time_steps(model, warmup=3, steps=2, device='cpu')

    assert len(times) == 2 and first > 0
    assert events == ['step'] * 3 + ['reset'] + ['step'] * 2
