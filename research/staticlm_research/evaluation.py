"""Metrics of the research models, and the evaluation arguments they read.

The ReScan decoder is scored from its sentence vector (`noise_ratios`, `greedy`). A SpanLM model is scored on how
close its regressed plan is to the true span vector, and with `plan: flow` on the text its flow head generates.
"""

import dataclasses
from collections import Counter
from itertools import pairwise
from typing import Annotated

import torch
import torch.nn.functional as F
from pydantic import Field
from pydantic.dataclasses import dataclass

from staticlm.cli.arguments import EvalArguments
from staticlm.evaluation import PerBlockMetrics, continuation_metrics, token_cross_entropy
from staticlm.models.static_lm.modeling_static_lm import StaticLMForCausalLM
from staticlm_research.rescan.modeling_rescan import ReScanDecoder
from staticlm_research.span_lm.configuration_span_lm import REGRESSED_PLANS, PlanSource
from staticlm_research.span_lm.modeling_span_lm import SpanLM


@dataclass
class ResearchEvalArguments(EvalArguments):
    """`EvalArguments` with the settings of the research models' metrics.

    A `span_lm` model with `plan: flow` samples each span vector with each of `flow_steps`, and also decodes the true
    span vectors (`oracle`).
    """

    # The values name metrics (ce_noise0.2), so an integer from a YAML file becomes a float.
    noise_ratios: Annotated[
        list[float],
        Field(
            description='For each ratio, also score with noise of that relative length on the sentence vector. '
            'ReScan decoder only.'
        ),
    ] = dataclasses.field(default_factory=list)
    greedy: Annotated[
        bool,
        Field(description='Also decode greedily from the true sentence vector and score word overlap. ReScan only.'),
    ] = False
    flow_steps: Annotated[
        list[Annotated[int, Field(ge=1)]], Field(description='Euler steps of the flow sampler for span_lm.')
    ] = dataclasses.field(default_factory=lambda: [32, 8])
    score_from: Annotated[
        int | None,
        Field(
            ge=0,
            description='Also score a causal language model on the predictions made at positions from this one on '
            '(ce_from<N>: the tokens after position N, each from the positions before it).',
        ),
    ] = None

    def __post_init__(self) -> None:
        super().__post_init__()
        # Each value names its own metrics; a repeat would add the same blocks twice to one metric.
        if len(set(self.flow_steps)) != len(self.flow_steps):
            raise ValueError(f'flow_steps must be distinct, got {self.flow_steps}')


def causal_lm_metrics(model: StaticLMForCausalLM, batch: torch.Tensor, args: ResearchEvalArguments) -> PerBlockMetrics:
    """`ce` as `staticlm eval` scores it, and with `score_from` N, `ce_from<N>`, the mean over the predictions made at
    positions N to the block's last but one."""
    logits = model(batch, use_cache=False).logits
    assert logits is not None
    losses = token_cross_entropy(logits[:, :-1], batch[:, 1:])
    yield 'ce', losses.mean(dim=1)
    if args.score_from is not None:
        if args.score_from >= batch.shape[1] - 1:
            raise ValueError(f'score_from must be below {batch.shape[1] - 1}, the last scored position')
        yield f'ce_from{args.score_from}', losses[:, args.score_from :].mean(dim=1)


def quarter_means(per_token: torch.Tensor) -> list[torch.Tensor]:
    """Split positions into four nearly equal parts and average each per block.

    Args:
        per_token: `(B, T)` values.

    Returns:
        Four `(B,)` tensors, first quarter of the sentence first.
    """
    return [part.mean(dim=1) for part in torch.tensor_split(per_token, 4, dim=1)]


def bag_overlap(generated: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    """Fraction of reference tokens produced, counting repeats (multiset intersection over length).

    Args:
        generated: `(B, T)` token ids.
        reference: `(B, T)` token ids.

    Returns:
        `(B,)` overlaps in [0, 1].
    """
    scores = [sum((Counter(g) & Counter(r)).values()) / len(r) for g, r in zip(generated.tolist(), reference.tolist())]
    return torch.tensor(scores)


def bigram_overlap(generated: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    """Fraction of reference bigrams produced, counting repeats.

    Args:
        generated: `(B, T)` token ids, `T >= 2`.
        reference: `(B, T)` token ids.

    Returns:
        `(B,)` overlaps in [0, 1].
    """
    scores = []
    for g, r in zip(generated.tolist(), reference.tolist()):
        common = Counter(pairwise(g)) & Counter(pairwise(r))
        scores.append(sum(common.values()) / (len(r) - 1))
    return torch.tensor(scores)


def _token_ce(model: ReScanDecoder, batch: torch.Tensor, noise_std: float = 0.0) -> torch.Tensor:
    logits = model(batch, noise_std=noise_std).logits
    assert logits is not None
    return token_cross_entropy(logits, batch)


def rescan_metrics(model: ReScanDecoder, batch: torch.Tensor, args: ResearchEvalArguments) -> PerBlockMetrics:
    """Reconstruction cross-entropy, per quarter of the block, with noise on the sentence vector, and greedy overlap."""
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


def span_metrics(model: SpanLM, batch: torch.Tensor, args: ResearchEvalArguments) -> PerBlockMetrics:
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
    model: SpanLM, evaluator: StaticLMForCausalLM, batch: torch.Tensor, args: ResearchEvalArguments
) -> PerBlockMetrics:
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
