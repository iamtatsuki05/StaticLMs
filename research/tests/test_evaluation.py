"""The research models' metrics, through `staticlms_research.evaluate.evaluate`."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from staticlms import StaticLMConfig, StaticLMForCausalLM
from staticlms.data import DataArguments
from staticlms.models.static_lm.modeling_static_lm import INPUT_EMBEDDINGS
from staticlms_research import ReScanConfig, ReScanDecoder, SpanLM, SpanLMConfig
from staticlms_research.eval_metrics import ResearchEvalArguments
from staticlms_research.evaluate import evaluate, main
from staticlms_research.input_variants import INPUT_VARIANTS
from tests.config_files import write_config
from tests.text_configs import SMALL_GPT2
from tests.text_data import FIRST_WORD_ID, save_tokenizer, write_text

SPAN_FIELDS: dict[str, Any] = {'vocab_size': 20, 'embedding_size': 4, 'hidden_size': 16, 'planner_layers': 1}
SPAN_FIELDS |= {'max_position_embeddings': 16, 'span_length': 4}


def _arguments(
    tmp_path: Path, max_eval_samples: int = 10, **overrides: Any
) -> tuple[ResearchEvalArguments, DataArguments]:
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
    return ResearchEvalArguments(**(fields | overrides)), data


def test_rescan_decoder_metrics(tmp_path: Path) -> None:
    torch.manual_seed(0)
    config = ReScanConfig(
        vocab_size=20, embedding_size=4, hidden_size=16, num_hidden_layers=1, max_position_embeddings=8
    )
    ReScanDecoder(config, torch.randn(20, 4)).save_pretrained(tmp_path / 'model')

    result = evaluate(*_arguments(tmp_path, noise_ratios=[0.2, 0.5], greedy=True))

    assert result.num_blocks == 10 and result.block_size == 8
    assert set(result.metrics) == {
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
    ce = result.metrics['ce']
    assert ce['ci_low'] <= ce['mean'] <= ce['ci_high']
    assert np.mean([result.metrics[f'ce_q{i}']['mean'] for i in range(4)]) == pytest.approx(ce['mean'])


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

    assert set(result.metrics) == expected
    for name in expected - {'ce'}:
        assert -1.0 <= result.metrics[name]['mean'] <= 1.0


def test_span_model_blocks_must_hold_whole_spans(tmp_path: Path) -> None:
    SpanLM(SpanLMConfig(**SPAN_FIELDS), torch.randn(20, 4)).save_pretrained(tmp_path / 'model')
    args, data_args = _arguments(tmp_path)
    data_args.block_size = 6
    with pytest.raises(ValueError, match=r'block_size 6 must be a multiple of the span_length of the model \(4\)'):
        evaluate(args, data_args)


def test_flow_generation_scores_samples_and_the_oracle(tmp_path: Path) -> None:
    torch.manual_seed(0)
    StaticLMForCausalLM(
        StaticLMConfig(vocab_size=20, embedding_size=4, text_config=SMALL_GPT2 | {'n_embd': 16}),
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
    assert set(result.metrics) == {'ce', 'gold/nll', 'gold/distinct'} | flow | oracle

    reordered = evaluate(
        *_arguments(
            tmp_path,
            max_eval_samples=6,
            evaluator_name_or_path=str(tmp_path / 'evaluator'),
            prefix_length=8,
            max_new_tokens=8,
            flow_steps=[2, 4],
            output_file=str(tmp_path / 'eval_reordered.json'),
        )
    )
    single = evaluate(
        *_arguments(
            tmp_path,
            max_eval_samples=6,
            evaluator_name_or_path=str(tmp_path / 'evaluator'),
            prefix_length=8,
            max_new_tokens=8,
            flow_steps=[2],
            output_file=str(tmp_path / 'eval_single.json'),
        )
    )
    for key, stats in single.metrics.items():
        if key.startswith('flow2/'):
            assert result.metrics[key]['mean'] == pytest.approx(stats['mean'])
            assert reordered.metrics[key]['mean'] == pytest.approx(stats['mean'])


@pytest.mark.parametrize('overrides', [{'plan': 'joint'}, {}])
def test_flow_generation_needs_a_flow_plan_and_whole_spans(tmp_path: Path, overrides: dict[str, Any]) -> None:
    torch.manual_seed(0)
    StaticLMForCausalLM(
        StaticLMConfig(vocab_size=20, embedding_size=4, text_config=SMALL_GPT2 | {'n_embd': 16}),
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


@pytest.mark.parametrize('backend', [None, 'torch'])
@pytest.mark.parametrize('overrides', [{'greedy': True}, {'noise_ratios': [0.2]}])
def test_decoder_options_are_refused_for_a_language_model(
    tmp_path: Path, overrides: dict[str, Any], backend: str | None
) -> None:
    torch.manual_seed(0)
    StaticLMForCausalLM(
        StaticLMConfig(vocab_size=20, embedding_size=4, text_config=SMALL_GPT2 | {'n_embd': 16, 'n_positions': 16}),
        torch.randn(20, 4),
    ).save_pretrained(tmp_path / 'model')
    with pytest.raises(ValueError, match='Set noise_ratios: \\[\\] and greedy: false'):
        evaluate(*_arguments(tmp_path, backend=backend, **overrides))


def test_a_language_model_is_scored_as_by_staticlms_eval(tmp_path: Path) -> None:
    torch.manual_seed(0)
    StaticLMForCausalLM(
        StaticLMConfig(vocab_size=20, embedding_size=4, text_config=SMALL_GPT2 | {'n_embd': 16, 'n_positions': 16}),
        torch.randn(20, 4),
    ).save_pretrained(tmp_path / 'model')
    assert set(evaluate(*_arguments(tmp_path)).metrics) == {'ce'}


def test_main_loads_an_input_variant_without_its_registration_by_the_caller(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(INPUT_EMBEDDINGS, 'static_small16', INPUT_VARIANTS['static_small16'])
    torch.manual_seed(0)
    config = StaticLMConfig(vocab_size=20, embedding_size=4, input_embedding='static_small16', text_config=SMALL_GPT2)
    StaticLMForCausalLM(config, torch.randn(20, 4)).save_pretrained(tmp_path / 'model')
    args, data = _arguments(tmp_path, noise_ratios=[], greedy=False)
    monkeypatch.delitem(INPUT_EMBEDDINGS, 'static_small16')

    fields: dict[str, Any] = {'model_name_or_path': args.model_name_or_path, 'output_file': args.output_file}
    fields |= {'validation_file': str(data.validation_file), 'per_device_eval_batch_size': 4, 'bootstrap_samples': 50}
    fields |= {'noise_ratios': [], 'greedy': False, 'block_size': 8}

    main([str(write_config(tmp_path / 'eval.yaml', fields))])

    assert 'ce' in json.loads(Path(args.output_file).read_text())['metrics']


def test_masked_lm_with_backend_raises_clear_masked_lm_error(tmp_path: Path) -> None:
    from staticlms import StaticLMForMaskedLM

    torch.manual_seed(0)
    bert_cfg = {
        'model_type': 'bert',
        'hidden_size': 16,
        'num_hidden_layers': 1,
        'num_attention_heads': 2,
        'intermediate_size': 32,
        'max_position_embeddings': 16,
        'vocab_size': 1,
        'hidden_dropout_prob': 0.0,
        'attention_probs_dropout_prob': 0.0,
    }
    StaticLMForMaskedLM(
        StaticLMConfig(vocab_size=20, embedding_size=4, text_config=bert_cfg), torch.randn(20, 4)
    ).save_pretrained(tmp_path / 'model')
    args, data = _arguments(tmp_path, backend='torch', noise_ratios=[], greedy=False)
    data.block_size = 8
    with pytest.raises(ValueError, match='a masked language model is scored on blocks in torch, without backend'):
        evaluate(args, data)
