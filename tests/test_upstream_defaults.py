"""Arguments taken over from transformers or torch keep the default of the installed original, so that a user who
knows the original is not surprised. A default that drifts from it fails here, and so does a new argument that takes
an upstream name with another default."""

import dataclasses
import inspect

import pytest
import torch
from transformers import TrainingArguments

from staticlm.cli.arguments import EvalArguments
from staticlm.training_args import StaticLMTrainingArguments

KEPT_APART = {
    # The author asked for WSD as the default schedule (2026-11-29).
    'lr_scheduler_type': 'warmup_stable_decay',
    # Waits for the GPU at every step; whether to follow transformers is the author's decision.
    'logging_nan_inf_filter': False,
}
"""Fields named after `TrainingArguments` that keep another default on purpose, with that default."""


def _defaults(cls: type) -> dict[str, object]:
    return {f.name: f.default for f in dataclasses.fields(cls) if f.default is not dataclasses.MISSING}


@pytest.mark.parametrize('cls', [StaticLMTrainingArguments, EvalArguments])
def test_fields_named_after_training_arguments_take_their_defaults(cls: type) -> None:
    upstream = _defaults(TrainingArguments)
    ours = _defaults(cls)
    differing = {name: value for name, value in ours.items() if name in upstream and value != upstream[name]}
    expected = {name: value for name, value in KEPT_APART.items() if name in ours}
    assert differing == expected


def test_muon_takes_torchs_defaults() -> None:
    muon = inspect.signature(torch.optim.Muon.__init__).parameters
    ours = _defaults(StaticLMTrainingArguments)
    assert ours['muon_learning_rate'] == muon['lr'].default
    assert ours['muon_momentum'] == muon['momentum'].default
