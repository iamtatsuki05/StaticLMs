"""Logits and loss must match the preliminary `sd.py` references stored by `scripts/tools/check_prelim_parity.py`."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from transformers import AutoConfig, AutoModel

import staticlm  # noqa: F401  # registers the models with AutoConfig / AutoModel

DATA = Path(__file__).parent / 'data'


def _cases(filename: str) -> dict[str, dict[str, np.ndarray]]:
    cases: dict[str, dict[str, np.ndarray]] = {}
    with np.load(DATA / filename) as data:
        for key in data.files:
            name, rest = key.split('/', 1)
            cases.setdefault(name, {})[rest] = data[key]
    return cases


RESCAN_CASES = _cases('prelim_parity.npz')
LM_CASES = _cases('prelim_lm_parity.npz')


def _configs(cases: dict[str, dict[str, np.ndarray]]) -> list[dict[str, object]]:
    return [json.loads(str(case['config'])) for case in cases.values()]


def test_rescan_reference_covers_all_backbones_and_conditionings() -> None:
    configs = _configs(RESCAN_CASES)
    assert {(c['backbone'], c['num_layers']) for c in configs} == {
        ('transformer', 0),
        ('transformer', 1),
        ('transformer', 4),
        ('gru', 1),
        ('lstm', 1),
    }
    assert {c['conditioning'] for c in configs} == {'raw', 'show_rows', 'residual'}


def test_lm_reference_covers_every_input_embedding() -> None:
    configs = _configs(LM_CASES)
    assert {(c['input_embedding'], c['num_layers']) for c in configs} == {
        (name, layers)
        for name in ('learned', 'static', 'static_small', 'static_unit', 'small_only')
        for layers in (0, 2)
    }


@pytest.mark.parametrize('case', [*RESCAN_CASES.values(), *LM_CASES.values()], ids=[*RESCAN_CASES, *LM_CASES])
def test_logits_and_loss_match_prelim(case: dict[str, np.ndarray]) -> None:
    model = AutoModel.from_config(AutoConfig.for_model(**json.loads(str(case['config'])))).eval()
    state = {key.removeprefix('state/'): torch.from_numpy(v) for key, v in case.items() if key.startswith('state/')}
    model.load_state_dict(state)
    input_ids = torch.from_numpy(case['input_ids'])

    with torch.no_grad():
        out = model(input_ids, labels=input_ids)

    torch.testing.assert_close(out.logits, torch.from_numpy(case['prelim_logits']), rtol=0, atol=1e-5)
    assert abs(out.loss.item() - float(case['prelim_loss'])) < 1e-5
