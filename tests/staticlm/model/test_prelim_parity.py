"""Logits must match the preliminary `sd.py` reference stored by `scripts/tools/check_prelim_parity.py`."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from staticlm import ReScanConfig, ReScanDecoder

REFERENCE = Path(__file__).parent / 'data' / 'prelim_parity.npz'


def _cases() -> dict[str, dict[str, np.ndarray]]:
    cases: dict[str, dict[str, np.ndarray]] = {}
    with np.load(REFERENCE) as data:
        for key in data.files:
            name, rest = key.split('/', 1)
            cases.setdefault(name, {})[rest] = data[key]
    return cases


CASES = _cases()


def test_reference_covers_all_backbones_and_conditionings() -> None:
    configs = [json.loads(str(case['config'])) for case in CASES.values()]
    assert {(c['backbone'], c['num_layers']) for c in configs} == {
        ('transformer', 0),
        ('transformer', 1),
        ('transformer', 4),
        ('gru', 1),
        ('lstm', 1),
    }
    assert {c['conditioning'] for c in configs} == {'raw', 'show_rows', 'residual'}


@pytest.mark.parametrize('name', sorted(CASES))
def test_logits_match_prelim(name: str) -> None:
    case = CASES[name]
    model = ReScanDecoder(ReScanConfig(**json.loads(str(case['config'])))).eval()
    state = {key.removeprefix('state/'): torch.from_numpy(v) for key, v in case.items() if key.startswith('state/')}
    model.load_state_dict(state)
    input_ids = torch.from_numpy(case['input_ids'])

    with torch.no_grad():
        out = model(input_ids, labels=input_ids)

    assert out.logits is not None and out.loss is not None
    torch.testing.assert_close(out.logits, torch.from_numpy(case['prelim_logits']), rtol=0, atol=1e-5)
    assert abs(out.loss.item() - float(case['prelim_ce'])) < 1e-5
