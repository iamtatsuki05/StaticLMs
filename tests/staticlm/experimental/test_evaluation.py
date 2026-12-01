"""The research models' metrics, through `staticlm.eval.run.evaluate`."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from staticlm import StaticLMConfig, StaticLMForCausalLM
from staticlm.data.language_modeling import DataArguments
from staticlm.eval.arguments import EvalArguments
from staticlm.eval.run import evaluate
from staticlm.experimental import ReScanConfig, ReScanDecoder, SpanLM, SpanLMConfig
from staticlm.models.static_lm.configuration_static_lm import DEFAULT_TEXT_CONFIG
from tests.staticlm.text_data import FIRST_WORD_ID, save_tokenizer, write_text

SPAN_FIELDS: dict[str, Any] = {'vocab_size': 20, 'embedding_size': 4, 'hidden_size': 16, 'planner_layers': 1}
SPAN_FIELDS |= {'max_position_embeddings': 16, 'span_length': 4}


def _arguments(tmp_path: Path, max_eval_samples: int = 10, **overrides: Any) -> tuple[EvalArguments, DataArguments]:
    """The tokenizer saved with the model, and 20 lines of 10 random words: 240 tokens."""
    save_tokenizer(tmp_path / 'model', 20)
    write_text(tmp_path / 'valid.txt', np.random.default_rng(0).integers(FIRST_WORD_ID, 20, (20, 10)))
    fields: dict[str, Any] = {
        'model_name_or_path': str(tmp_path / 'model'),
        'output_file': str(tmp_path / 'eval.json'),
        'per_device_eval_batch_size': 4,
        'bootstrap_samples': 50,
    }
    data = DataArguments(validation_file=str(tmp_path / 'valid.txt'), max_eval_samples=max_eval_samples)
    return EvalArguments(**(fields | overrides)), data


def test_rescan_decoder_metrics(tmp_path: Path) -> None:
    torch.manual_seed(0)
    config = ReScanConfig(
        vocab_size=20, embedding_size=4, hidden_size=16, num_hidden_layers=1, max_position_embeddings=8
    )
    ReScanDecoder(config, torch.randn(20, 4)).save_pretrained(tmp_path / 'model')

    result = evaluate(*_arguments(tmp_path, noise_ratios=[0.2, 0.5], greedy=True))

    assert result['num_blocks'] == 10 and result['block_size'] == 8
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
def test_span_model_metrics(tmp_path: Path, overrides: dict[str, Any], expected: set[str]) -> None:
    torch.manual_seed(0)
    SpanLM(SpanLMConfig(**SPAN_FIELDS | overrides), torch.randn(20, 4)).save_pretrained(tmp_path / 'model')

    result = evaluate(*_arguments(tmp_path))

    assert set(result['metrics']) == expected
    for name in expected - {'ce'}:
        assert -1.0 <= result['metrics'][name]['mean'] <= 1.0


def test_span_model_blocks_must_hold_whole_spans(tmp_path: Path) -> None:
    SpanLM(SpanLMConfig(**SPAN_FIELDS), torch.randn(20, 4)).save_pretrained(tmp_path / 'model')
    args, data_args = _arguments(tmp_path)
    data_args.block_size = 6
    with pytest.raises(ValueError, match=r'block_size 6 must be a multiple of the span_length of the model \(4\)'):
        evaluate(args, data_args)


def test_flow_generation_scores_samples_and_the_oracle(tmp_path: Path) -> None:
    torch.manual_seed(0)
    StaticLMForCausalLM(
        StaticLMConfig(vocab_size=20, embedding_size=4, text_config=DEFAULT_TEXT_CONFIG | {'n_embd': 16}),
        torch.randn(20, 4),
    ).save_pretrained(tmp_path / 'evaluator')
    SpanLM(SpanLMConfig(**SPAN_FIELDS, plan='flow'), torch.randn(20, 4)).save_pretrained(tmp_path / 'model')

    result = evaluate(
        *_arguments(
            tmp_path,
            max_eval_samples=6,
            evaluator_name_or_path=str(tmp_path / 'evaluator'),
            prefix_length=8,
            max_new_tokens=8,
            flow_steps=[4, 2],
        )
    )

    flow = {f'flow{steps}/{m}' for steps in (4, 2) for m in ('nll', 'distinct', 'match_gold', 'cos_to_gold_code')}
    flow |= {f'flow{steps}/recode_cos_{part}' for steps in (4, 2) for part in 'co'}
    oracle = {f'oracle/{m}' for m in ('nll', 'distinct', 'match_gold')}
    assert set(result['metrics']) == {'ce', 'gold/nll', 'gold/distinct'} | flow | oracle


@pytest.mark.parametrize('overrides', [{'plan': 'joint'}, {}])
def test_flow_generation_needs_a_flow_plan_and_whole_spans(tmp_path: Path, overrides: dict[str, Any]) -> None:
    torch.manual_seed(0)
    StaticLMForCausalLM(
        StaticLMConfig(vocab_size=20, embedding_size=4, text_config=DEFAULT_TEXT_CONFIG | {'n_embd': 16}),
        torch.randn(20, 4),
    ).save_pretrained(tmp_path / 'evaluator')
    config = SpanLMConfig(**SPAN_FIELDS | {'plan': 'flow'} | overrides)
    SpanLM(config, torch.randn(20, 4)).save_pretrained(tmp_path / 'model')
    prefix_length = 8 if overrides else 6  # 6 is not a multiple of span_length 4
    arguments = _arguments(
        tmp_path, evaluator_name_or_path=str(tmp_path / 'evaluator'), prefix_length=prefix_length, max_new_tokens=8
    )
    with pytest.raises(ValueError, match='needs plan=flow and prefix_length and max_new_tokens that are multiples'):
        evaluate(*arguments)
