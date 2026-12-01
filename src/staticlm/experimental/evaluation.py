"""`staticlm-eval` metrics of the research models.

The ReScan decoder is scored from its sentence vector (`noise_ratios`, `greedy`). A SpanLM model is scored on how
close its regressed plan is to the true span vector, and with `plan: flow` on the text its flow head generates.
"""

import torch
import torch.nn.functional as F

from staticlm.eval.arguments import EvalArguments
from staticlm.eval.metrics import (
    PerWindowMetrics,
    bag_overlap,
    bigram_overlap,
    continuation_metrics,
    quarter_means,
    token_cross_entropy,
)
from staticlm.experimental.rescan.modeling_rescan import ReScanDecoder
from staticlm.experimental.span_lm.configuration_span_lm import REGRESSED_PLANS, PlanSource
from staticlm.experimental.span_lm.modeling_span_lm import SpanLM
from staticlm.models.static_lm.modeling_static_lm import StaticLMForCausalLM


def _token_ce(model: ReScanDecoder, batch: torch.Tensor, noise_std: float = 0.0) -> torch.Tensor:
    logits = model(batch, noise_std=noise_std).logits
    assert logits is not None
    return token_cross_entropy(logits, batch)


def rescan_metrics(model: ReScanDecoder, batch: torch.Tensor, args: EvalArguments) -> PerWindowMetrics:
    """Reconstruction cross-entropy, per quarter of the window, with noise on the sentence vector, and greedy overlap."""
    ce = _token_ce(model, batch)
    yield 'ce', ce.mean(dim=1)
    for i, quarter in enumerate(quarter_means(ce)):
        yield f'ce_q{i}', quarter
    for ratio in args.noise_ratios:
        yield f'ce_noise{ratio}', _token_ce(model, batch, ratio).mean(dim=1)
    if args.greedy:
        generated = model.generate(model.sentence_embedding(batch), batch.shape[1])
        yield 'gen_bag_overlap', bag_overlap(generated, batch)
        yield 'gen_bigram_overlap', bigram_overlap(generated, batch)


def span_metrics(model: SpanLM, batch: torch.Tensor, args: EvalArguments) -> PerWindowMetrics:
    """Cross-entropy of the realizer and, for a regressed plan, its cosine to the true span vector."""
    if not model.config.planner_only:
        logits = model(batch).logits
        assert logits is not None
        yield 'ce', token_cross_entropy(logits, batch).mean(dim=1)
    if model.plan_source not in REGRESSED_PLANS:
        return
    # How close the regressed plan is to the true span vector, as in the preliminary experiment.
    spans = batch.view(batch.shape[0], -1, model.config.span_length)
    codes = model.span_codes(spans)
    predicted, target = model.predict_plan(spans, codes).float(), model.target_code(codes)
    D = model.config.embedding_size
    yield 'cos_c', F.cosine_similarity(predicted[..., :D], target[..., :D], dim=-1).mean(dim=1)
    if model.with_order:
        yield 'cos_o', F.cosine_similarity(predicted[..., D:], target[..., D:], dim=-1).mean(dim=1)
        first = (predicted[..., D:] @ F.normalize(model.static_table, dim=1).T).argmax(dim=-1)
        yield 'first_tok_acc', (first == spans[:, :, 0]).float().mean(dim=1)


def flow_generation(
    model: SpanLM, evaluator: StaticLMForCausalLM, batch: torch.Tensor, args: EvalArguments
) -> PerWindowMetrics:
    """Text sampled with each of `flow_steps`, and decoded from the true span vectors (`oracle`)."""
    K, D = model.config.span_length, model.config.embedding_size
    prefix_length, max_new_tokens = args.prefix_length, args.max_new_tokens
    if model.plan_source != PlanSource.FLOW or max_new_tokens % K or prefix_length % K:
        raise ValueError(
            f'generation from a span_lm model needs plan=flow and prefix_length and max_new_tokens that are multiples '
            f'of span_length ({K}); got plan={model.plan_source.value!r}, {prefix_length} and {max_new_tokens}'
        )
    yield from continuation_metrics('gold', batch, batch, evaluator, prefix_length, max_new_tokens)
    first, count = prefix_length // K, max_new_tokens // K
    end = prefix_length + max_new_tokens
    prompt = batch[:, :prefix_length]
    true_codes = model.target_code(model.span_codes(batch[:, :end].view(batch.shape[0], -1, K)))[:, first:]
    for steps in args.flow_steps:
        tokens, samples = model.generate(prompt, count, steps)
        yield from continuation_metrics(f'flow{steps}', tokens, batch, evaluator, prefix_length, max_new_tokens)
        yield f'flow{steps}/cos_to_gold_code', F.cosine_similarity(samples, true_codes, dim=-1).mean(dim=1)
        # How far the decoded span is from the vector it was decoded from.
        recoded = model.span_codes(tokens[:, :end].view(batch.shape[0], -1, K))
        yield (
            f'flow{steps}/recode_cos_c',
            F.cosine_similarity(samples[..., :D], recoded.content[:, first:], dim=-1).mean(1),
        )
        if model.with_order:
            cos_o = F.cosine_similarity(samples[..., D:], recoded.order[:, first:], dim=-1)
            yield f'flow{steps}/recode_cos_o', cos_o.mean(dim=1)
    oracle = model.decode_spans(prompt, true_codes)
    yield from continuation_metrics('oracle', oracle, batch, evaluator, prefix_length, max_new_tokens)
