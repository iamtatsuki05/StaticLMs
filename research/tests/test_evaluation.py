"""The research models' metrics, through `staticlm_research.evaluate.evaluate`."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from staticlm import StaticLMConfig, StaticLMForCausalLM
from staticlm.data import DataArguments
from staticlm.models.static_lm.modeling_static_lm import INPUT_EMBEDDINGS
from staticlm_research import ReScanConfig, ReScanDecoder, SpanLM, SpanLMConfig
from staticlm_research.evaluate import evaluate, main
from staticlm_research.evaluation import ResearchEvalArguments, causal_lm_metrics
from staticlm_research.input_variants import INPUT_VARIANTS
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


def test_a_language_model_is_scored_as_by_staticlm_eval(tmp_path: Path) -> None:
    torch.manual_seed(0)
    StaticLMForCausalLM(
        StaticLMConfig(vocab_size=20, embedding_size=4, text_config=SMALL_GPT2 | {'n_embd': 16, 'n_positions': 16}),
        torch.randn(20, 4),
    ).save_pretrained(tmp_path / 'model')
    assert set(evaluate(*_arguments(tmp_path)).metrics) == {'ce'}


def test_score_from_adds_the_mean_over_the_later_predictions_and_keeps_ce(tmp_path: Path) -> None:
    torch.manual_seed(0)
    model = StaticLMForCausalLM(
        StaticLMConfig(vocab_size=20, embedding_size=4, text_config=SMALL_GPT2 | {'n_embd': 16, 'n_positions': 16}),
        torch.randn(20, 4),
    ).eval()
    model.save_pretrained(tmp_path / 'model')
    plain = evaluate(*_arguments(tmp_path)).metrics
    scored = evaluate(*_arguments(tmp_path, score_from=3)).metrics
    assert set(scored) == {'ce', 'ce_from3'} and scored['ce'] == plain['ce']

    batch = torch.randint(FIRST_WORD_ID, 20, (3, 8), generator=torch.Generator().manual_seed(1))
    metrics = dict(causal_lm_metrics(model, batch, _arguments(tmp_path, score_from=3)[0]))
    with torch.no_grad():
        logits = model(batch).logits
    # The prediction at position t is of token t + 1; positions 3 to 6 predict tokens 4 to 7.
    later = F.cross_entropy(logits[:, 3:7].reshape(-1, 20), batch[:, 4:].reshape(-1), reduction='none').view(3, 4)
    torch.testing.assert_close(metrics['ce_from3'], later.mean(dim=1))
    with pytest.raises(ValueError, match='score_from must be below 7'):
        dict(causal_lm_metrics(model, batch, _arguments(tmp_path, score_from=7)[0]))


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
