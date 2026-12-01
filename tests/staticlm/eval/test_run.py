import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from pydantic import ValidationError

from staticlm import StaticLMConfig, StaticLMForCausalLM
from staticlm.eval.run import EvalArguments, GenerationArguments, _continuation_metrics, _lm_generation, evaluate
from staticlm.experimental import ReScanConfig, ReScanDecoder, SpanLM, SpanLMConfig
from staticlm.models.static_lm.configuration_static_lm import DEFAULT_TEXT_CONFIG


def _text_config(max_position_embeddings: int = 16) -> dict[str, Any]:
    return DEFAULT_TEXT_CONFIG | {'n_embd': 16, 'n_positions': max_position_embeddings}


def test_evaluate_writes_every_metric_with_intervals(tmp_path: Path) -> None:
    torch.manual_seed(0)
    config = ReScanConfig(
        vocab_size=20, embedding_size=4, hidden_size=16, num_hidden_layers=1, max_position_embeddings=8
    )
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
    config = StaticLMConfig(vocab_size=20, embedding_size=4, text_config=_text_config())
    StaticLMForCausalLM(config, torch.randn(20, 4)).save_pretrained(tmp_path / 'model')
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
    # The windows' mean cross-entropy is the model's own next-token loss on them.
    windows = torch.from_numpy(np.fromfile(tmp_path / 'valid.bin', dtype=np.uint16)[:160].astype(np.int64)).view(
        10, 16
    )
    with torch.no_grad():
        loss = StaticLMForCausalLM.from_pretrained(tmp_path / 'model')(windows, labels=windows).loss
    assert result['metrics']['ce']['mean'] == pytest.approx(loss.item(), rel=1e-5)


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
    fields: dict[str, Any] = {'vocab_size': 20, 'embedding_size': 4, 'hidden_size': 16, 'planner_layers': 1}
    fields |= {'max_position_embeddings': 16, 'span_length': 4}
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


def _save_lm(path: Path, max_position_embeddings: int = 16) -> None:
    torch.manual_seed(0)
    StaticLMForCausalLM(
        StaticLMConfig(vocab_size=20, embedding_size=4, text_config=_text_config(max_position_embeddings)),
        torch.randn(20, 4),
    ).save_pretrained(path)


def _generation_arguments(tmp_path: Path, model_path: Path) -> EvalArguments:
    np.random.default_rng(0).integers(0, 20, 200).astype(np.uint16).tofile(tmp_path / 'valid.bin')
    return EvalArguments(
        model_path=str(model_path),
        eval_file=tmp_path / 'valid.bin',
        output_file=tmp_path / 'eval.json',
        max_windows=6,
        batch_size=4,
        bootstrap_samples=50,
        noise_ratios=[],
        greedy=False,
        generation=GenerationArguments(
            evaluator_path=str(tmp_path / 'evaluator'), prefix_length=8, num_tokens=8, temperatures=[1.0, 0.7],
            flow_steps=[4, 2],
        ),
    )  # fmt: skip


def test_continuation_nll_is_the_evaluator_loss_on_the_new_tokens() -> None:
    torch.manual_seed(0)
    evaluator = StaticLMForCausalLM(
        StaticLMConfig(vocab_size=20, embedding_size=4, text_config=_text_config()), torch.randn(20, 4)
    ).eval()
    gen = GenerationArguments(evaluator_path='unused', prefix_length=8, num_tokens=8)
    tokens = torch.randint(0, 20, (4, 16))
    labels = tokens.clone()
    labels[:, :8] = -100

    metrics = dict(_continuation_metrics('gold', tokens, tokens, evaluator, gen))

    with torch.no_grad():
        loss = evaluator(tokens, labels=labels).loss
    torch.testing.assert_close(metrics['gold/nll'].mean(), loss)


def test_generation_scores_samples_of_a_language_model(tmp_path: Path) -> None:
    _save_lm(tmp_path / 'evaluator')
    _save_lm(tmp_path / 'model')

    result = evaluate(_generation_arguments(tmp_path, tmp_path / 'model'))

    labels = ['gold', 'sample_t1.0', 'sample_t0.7']
    expected = {'ce'} | {f'{label}/{m}' for label in labels for m in ('nll', 'distinct', 'match_gold')}
    assert set(result['metrics']) == expected - {'gold/match_gold'}
    assert all(0 < result['metrics'][f'{label}/distinct']['mean'] <= 1 for label in labels)


def test_language_model_samples_are_drawn_from_the_full_softmax() -> None:
    # More tokens than transformers' default top_k=50, so a truncated distribution would draw other tokens.
    vocab_size, prefix, new = 97, 8, 8
    config = StaticLMConfig(vocab_size=vocab_size, embedding_size=4, text_config=_text_config())
    torch.manual_seed(0)
    model, evaluator = (StaticLMForCausalLM(config, torch.randn(vocab_size, 4)).eval() for _ in range(2))
    batch = torch.randint(0, vocab_size, (4, prefix + new))
    gen = GenerationArguments(evaluator_path='unused', prefix_length=prefix, num_tokens=new)

    torch.manual_seed(0)
    metrics = dict(_lm_generation(model, evaluator, batch, gen))

    torch.manual_seed(0)
    for temperature in gen.temperatures:
        tokens = batch[:, :prefix]
        for _ in range(new):
            with torch.no_grad():
                scores = model(tokens).logits[:, -1]
            tokens = torch.cat([tokens, torch.multinomial(torch.softmax(scores / temperature, dim=-1), 1)], dim=1)
        for name, value in _continuation_metrics(f'sample_t{temperature}', tokens, batch, evaluator, gen):
            torch.testing.assert_close(metrics[name], value, rtol=0, atol=0)


def test_generation_scores_flow_samples_and_the_oracle(tmp_path: Path) -> None:
    _save_lm(tmp_path / 'evaluator')
    torch.manual_seed(0)
    config = SpanLMConfig(
        vocab_size=20,
        embedding_size=4,
        hidden_size=16,
        planner_layers=1,
        max_position_embeddings=16,
        span_length=4,
        plan='flow',
    )
    SpanLM(config, torch.randn(20, 4)).save_pretrained(tmp_path / 'model')

    result = evaluate(_generation_arguments(tmp_path, tmp_path / 'model'))

    flow = {f'flow{steps}/{m}' for steps in (4, 2) for m in ('nll', 'distinct', 'match_gold', 'cos_to_gold_code')}
    flow |= {f'flow{steps}/recode_cos_{part}' for steps in (4, 2) for part in 'co'}
    oracle = {f'oracle/{m}' for m in ('nll', 'distinct', 'match_gold')}
    assert set(result['metrics']) == {'ce', 'gold/nll', 'gold/distinct'} | flow | oracle


@pytest.mark.parametrize(('num_tokens', 'evaluator_positions'), [(9, 16), (8, 15)])
def test_generation_longer_than_the_window_or_the_evaluator_is_refused(
    tmp_path: Path, num_tokens: int, evaluator_positions: int
) -> None:
    _save_lm(tmp_path / 'evaluator', evaluator_positions)
    _save_lm(tmp_path / 'model')
    args = _generation_arguments(tmp_path, tmp_path / 'model')
    assert args.generation is not None
    args.generation.num_tokens = num_tokens
    with pytest.raises(ValueError, match=f'prefix_length \\+ num_tokens is {8 + num_tokens}, but the windows hold 16'):
        evaluate(args)


def test_generation_needs_a_language_model_evaluator(tmp_path: Path) -> None:
    _save_lm(tmp_path / 'model')
    ReScanDecoder(
        ReScanConfig(vocab_size=20, embedding_size=4, max_position_embeddings=16), torch.randn(20, 4)
    ).save_pretrained(tmp_path / 'evaluator')
    with pytest.raises(ValueError, match='must hold a static_lm model'):
        evaluate(_generation_arguments(tmp_path, tmp_path / 'model'))


@pytest.mark.parametrize('overrides', [{'flow_steps': [0]}, {'flow_steps': [8, 8]}, {'temperatures': [0.0]}])
def test_generation_rejects_bad_sampler_settings(overrides: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        GenerationArguments(evaluator_path='unused', **overrides)
