"""Arguments taken over from transformers or torch keep the default of the installed original, so that a user who
knows the original is not surprised. A default that drifts from it fails here."""

import dataclasses
import inspect

import pytest
import torch
from transformers import TrainingArguments

from staticlm.cli.arguments import EvalArguments
from staticlm.training_args import StaticLMTrainingArguments


def _default(cls: type, name: str) -> object:
    return {f.name: f.default for f in dataclasses.fields(cls)}[name]


@pytest.mark.parametrize('name', ['per_device_eval_batch_size', 'bf16', 'seed', 'log_level'])
def test_staticlm_eval_takes_the_training_arguments_defaults(name: str) -> None:
    assert _default(EvalArguments, name) == _default(TrainingArguments, name)


def test_muon_takes_torchs_defaults() -> None:
    muon = inspect.signature(torch.optim.Muon.__init__).parameters
    assert _default(StaticLMTrainingArguments, 'muon_learning_rate') == muon['lr'].default
    assert _default(StaticLMTrainingArguments, 'muon_momentum') == muon['momentum'].default
