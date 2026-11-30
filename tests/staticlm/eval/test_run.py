import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from staticlm import ReScanConfig, ReScanDecoder, SpanLM, SpanLMConfig, StaticLM, StaticLMConfig
from staticlm.eval.run import EvalArguments, evaluate


def test_evaluate_writes_every_metric_with_intervals(tmp_path: Path) -> None:
    torch.manual_seed(0)
    config = ReScanConfig(vocab_size=20, static_dim=4, hidden_size=16, num_layers=1, max_positions=8)
    ReScanDecoder(config, torch.randn(20, 4)).save_pretrained(tmp_path / 'model')
    np.random.default_rng(0).integers(0, 20, 100).astype(np.uint16).tofile(tmp_path / 'valid.bin')

    result = evaluate(
        EvalArguments(
            model_path=str(tmp_path / 'model'),
            eval_file=tmp_path / 'valid.bin',
            output_file=tmp_path / 'eval.json',
            max_windows=10,
            batch_size=4,
            bootstrap_samples=50,
        )
    )

    assert json.loads((tmp_path / 'eval.json').read_text()) == result
    assert result['num_windows'] == 10 and result['window_length'] == 8
    assert set(result['metrics']) == {
        'ce',
        'ce_q0',
        'ce_q1',
        'ce_q2',
        'ce_q3',
        'ce_noise0.2',
        'ce_noise0.5',
        'gen_bag_overlap',
        'gen_bigram_overlap',
    }
    ce = result['metrics']['ce']
    assert ce['ci_low'] <= ce['mean'] <= ce['ci_high']
    assert np.mean([result['metrics'][f'ce_q{i}']['mean'] for i in range(4)]) == pytest.approx(ce['mean'])


def _lm_arguments(tmp_path: Path, **overrides: Any) -> EvalArguments:
    torch.manual_seed(0)
    config = StaticLMConfig(vocab_size=20, static_dim=4, hidden_size=16, num_layers=1, max_positions=16)
    StaticLM(config, torch.randn(20, 4)).save_pretrained(tmp_path / 'model')
    np.random.default_rng(0).integers(0, 20, 200).astype(np.uint16).tofile(tmp_path / 'valid.bin')
    fields: dict[str, Any] = {
        'model_path': str(tmp_path / 'model'),
        'eval_file': tmp_path / 'valid.bin',
        'output_file': tmp_path / 'eval.json',
        'max_windows': 10,
        'batch_size': 4,
        'bootstrap_samples': 50,
        'noise_ratios': [],
        'greedy': False,
    }
    return EvalArguments(**(fields | overrides))


def test_evaluate_scores_a_language_model(tmp_path: Path) -> None:
    result = evaluate(_lm_arguments(tmp_path))

    assert result['num_windows'] == 10 and result['window_length'] == 16
    assert set(result['metrics']) == {'ce'}


@pytest.mark.parametrize('overrides', [{'greedy': True}, {'noise_ratios': [0.2]}])
def test_decoder_options_are_refused_for_a_language_model(tmp_path: Path, overrides: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match='Set noise_ratios: \\[\\] and greedy: false'):
        evaluate(_lm_arguments(tmp_path, **overrides))


@pytest.mark.parametrize(
    ('overrides', 'expected'),
    [
        ({}, {'ce', 'cos_c', 'cos_o', 'first_tok_acc'}),
        ({'target': 'content'}, {'ce', 'cos_c'}),
        ({'planner_only': True}, {'cos_c', 'cos_o', 'first_tok_acc'}),
        ({'plan': 'free'}, {'ce'}),
        ({'plan': 'oracle'}, {'ce'}),
    ],
)
def test_evaluate_scores_a_span_model(tmp_path: Path, overrides: dict[str, Any], expected: set[str]) -> None:
    torch.manual_seed(0)
    fields: dict[str, Any] = {'vocab_size': 20, 'static_dim': 4, 'hidden_size': 16, 'planner_layers': 1}
    fields |= {'max_positions': 16, 'span_length': 4}
    SpanLM(SpanLMConfig(**fields | overrides), torch.randn(20, 4)).save_pretrained(tmp_path / 'model')
    np.random.default_rng(0).integers(0, 20, 200).astype(np.uint16).tofile(tmp_path / 'valid.bin')

    result = evaluate(
        EvalArguments(
            model_path=str(tmp_path / 'model'),
            eval_file=tmp_path / 'valid.bin',
            output_file=tmp_path / 'eval.json',
            max_windows=10,
            batch_size=4,
            bootstrap_samples=50,
            noise_ratios=[],
            greedy=False,
        )
    )

    assert set(result['metrics']) == expected
    for name in expected - {'ce'}:
        assert -1.0 <= result['metrics'][name]['mean'] <= 1.0
