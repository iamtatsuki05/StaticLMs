import contextlib
import json
import logging
from collections.abc import Callable, Iterator
from functools import partial
from itertools import chain
from pathlib import Path
from typing import Annotated, Any

import fire
import torch
import torch.nn.functional as F
from pydantic import BaseModel, ConfigDict, Field, field_validator
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, PreTrainedModel

from staticlm.common.utils.cli_utils import load_cli_config
from staticlm.common.utils.logging_utils import configure_cli_logging
from staticlm.data.window_dataset import ContiguousWindowDataset
from staticlm.eval.metrics import (
    bag_overlap,
    bigram_overlap,
    bootstrap_interval,
    distinct_ratio,
    quarter_means,
    token_cross_entropy,
)
from staticlm.experimental.rescan.modeling_rescan import ReScanDecoder
from staticlm.experimental.span_lm.configuration_span_lm import REGRESSED_PLANS, PlanSource
from staticlm.experimental.span_lm.modeling_span_lm import SpanLM
from staticlm.models.static_lm.modeling_static_lm import StaticLMForCausalLM

logger = logging.getLogger(__name__)


class GenerationArguments(BaseModel):
    """Settings for scoring generated text, as in the preliminary experiment's `flow.py`.

    Each window's first `prefix_length` tokens are the prompt. The model appends `num_tokens` tokens, and a separately
    trained language model (the evaluator) scores them. A `static_lm` model samples at each temperature; a `span_lm`
    model with `plan: flow` samples each span vector with each number of Euler steps, and also decodes the true span
    vectors (`oracle`).

    Attributes:
        evaluator_path: A saved `static_lm` model that scores the generated tokens.
        prefix_length: Prompt tokens per window.
        num_tokens: Tokens to generate. A multiple of `span_length` for `span_lm`.
        temperatures: Sampling temperatures for `static_lm`.
        flow_steps: Euler steps of the flow sampler for `span_lm`.
    """

    model_config = ConfigDict(extra='forbid')

    evaluator_path: str
    prefix_length: int = Field(256, ge=1)
    num_tokens: int = Field(64, ge=2)
    temperatures: list[Annotated[float, Field(gt=0)]] = [1.0, 0.7]
    flow_steps: list[Annotated[int, Field(ge=1)]] = [32, 8]

    @field_validator('temperatures', 'flow_steps')
    @classmethod
    def _distinct(cls, values: list[Any]) -> list[Any]:
        # Each value names its own metrics; a repeat would add the same windows twice to one metric.
        if len(set(values)) != len(values):
            raise ValueError(f'values must be distinct, got {values}')
        return values


class EvalArguments(BaseModel):
    """Settings for `evaluate`.

    Attributes:
        model_path: Directory written by `save_pretrained`, or a Hub id.
        eval_file: `.bin` token file. Windows of `max_position_embeddings` tokens are taken from its start.
        output_file: Where to write the JSON result.
        max_windows: Number of windows to score.
        batch_size: Windows per forward pass.
        bf16: Run under bfloat16 autocast on CUDA. Ignored on CPU.
        noise_ratios: For each ratio, also score with noise of that relative length on the sentence vector. ReScan
            decoder only; must be empty for the language models.
        greedy: Also decode greedily from the true sentence vector and score word overlap. ReScan decoder only;
            must be false for the language models.
        bootstrap_samples: Resamples for the confidence intervals.
        seed: Seed for the noise, the sampling and the bootstrap.
        generation: Also generate continuations and score them (language models only).
    """

    model_config = ConfigDict(extra='forbid')

    model_path: str
    eval_file: Path
    output_file: Path
    max_windows: int = Field(4000, ge=1)
    batch_size: int = Field(256, ge=1)
    bf16: bool = True
    noise_ratios: list[float] = [0.2, 0.5]
    greedy: bool = True
    bootstrap_samples: int = Field(1000, ge=1)
    seed: int = 0
    generation: GenerationArguments | None = None


def _autocast(device: torch.device, bf16: bool) -> contextlib.AbstractContextManager[Any]:
    if device.type == 'cuda' and bf16:
        return torch.autocast('cuda', dtype=torch.bfloat16)
    return contextlib.nullcontext()


def _token_ce(model: ReScanDecoder, batch: torch.Tensor, noise_std: float = 0.0) -> torch.Tensor:
    logits = model(batch, noise_std=noise_std).logits
    assert logits is not None
    return token_cross_entropy(logits, batch)


PerWindowMetrics = Iterator[tuple[str, torch.Tensor]]


def _rescan_metrics(model: ReScanDecoder, batch: torch.Tensor, args: EvalArguments) -> PerWindowMetrics:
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


def _check_decoder_options(args: EvalArguments) -> None:
    if args.noise_ratios or args.greedy:
        raise ValueError(
            'noise_ratios and greedy score the ReScan decoder from its sentence vector; a language model has none. '
            'Set noise_ratios: [] and greedy: false'
        )


def _lm_metrics(model: SpanLM, batch: torch.Tensor, args: EvalArguments) -> PerWindowMetrics:
    logits = model(batch).logits
    assert logits is not None
    yield 'ce', token_cross_entropy(logits, batch).mean(dim=1)


def _causal_lm_metrics(model: StaticLMForCausalLM, batch: torch.Tensor, args: EvalArguments) -> PerWindowMetrics:
    # `logits[:, t]` predicts token `t + 1`, so the first token of each window is not scored.
    logits = model(batch).logits
    assert logits is not None
    yield 'ce', token_cross_entropy(logits[:, :-1], batch[:, 1:]).mean(dim=1)


def _span_metrics(model: SpanLM, batch: torch.Tensor, args: EvalArguments) -> PerWindowMetrics:
    if not model.config.planner_only:
        yield from _lm_metrics(model, batch, args)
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


def _continuation_metrics(
    label: str, tokens: torch.Tensor, reference: torch.Tensor, evaluator: StaticLMForCausalLM, gen: GenerationArguments
) -> PerWindowMetrics:
    end = gen.prefix_length + gen.num_tokens
    # The evaluator scores in float32 even under bf16, as flow.py's nll() did outside autocast.
    with torch.autocast(tokens.device.type, enabled=False):
        logits = evaluator(tokens[:, :end]).logits
    assert logits is not None
    new = slice(gen.prefix_length, end)
    yield f'{label}/nll', token_cross_entropy(logits[:, gen.prefix_length - 1 : end - 1], tokens[:, new]).mean(dim=1)
    yield f'{label}/distinct', distinct_ratio(tokens[:, new])
    if label != 'gold':
        yield f'{label}/match_gold', (tokens[:, new] == reference[:, new]).float().mean(dim=1)


def _lm_generation(
    model: StaticLMForCausalLM, evaluator: StaticLMForCausalLM, batch: torch.Tensor, gen: GenerationArguments
) -> PerWindowMetrics:
    yield from _continuation_metrics('gold', batch, batch, evaluator, gen)
    for temperature in gen.temperatures:
        # top_k=0 turns off transformers' default top_k=50, so each token is drawn from the full softmax as in flow.py.
        tokens = model.generate(
            batch[:, : gen.prefix_length],
            max_new_tokens=gen.num_tokens,
            do_sample=True,
            temperature=temperature,
            top_k=0,
        )
        yield from _continuation_metrics(f'sample_t{temperature}', tokens, batch, evaluator, gen)


def _flow_generation(
    model: SpanLM, evaluator: StaticLMForCausalLM, batch: torch.Tensor, gen: GenerationArguments
) -> PerWindowMetrics:
    K, D = model.config.span_length, model.config.embedding_size
    if model.plan_source != PlanSource.FLOW or gen.num_tokens % K or gen.prefix_length % K:
        raise ValueError(
            f'generation from a span_lm model needs plan=flow and prefix_length and num_tokens that are multiples of '
            f'span_length ({K}); got plan={model.plan_source.value!r}, {gen.prefix_length} and {gen.num_tokens}'
        )
    yield from _continuation_metrics('gold', batch, batch, evaluator, gen)
    first, count = gen.prefix_length // K, gen.num_tokens // K
    end = gen.prefix_length + gen.num_tokens
    prompt = batch[:, : gen.prefix_length]
    true_codes = model.target_code(model.span_codes(batch[:, :end].view(batch.shape[0], -1, K)))[:, first:]
    for steps in gen.flow_steps:
        tokens, samples = model.generate(prompt, count, steps)
        yield from _continuation_metrics(f'flow{steps}', tokens, batch, evaluator, gen)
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
    yield from _continuation_metrics('oracle', model.decode_spans(prompt, true_codes), batch, evaluator, gen)


GENERATORS: dict[type[PreTrainedModel], Callable[..., PerWindowMetrics]] = {
    StaticLMForCausalLM: _lm_generation,
    SpanLM: _flow_generation,
}
"""Model class -> generation metrics `(model, evaluator, batch, generation arguments)`."""


# Model class -> (check of the arguments, per-window metrics). A metric function yields `(name, (B,) values)`.
METRICS: dict[type[PreTrainedModel], tuple[Callable[[EvalArguments], None], Callable[..., PerWindowMetrics]]] = {
    ReScanDecoder: (lambda args: None, _rescan_metrics),
    StaticLMForCausalLM: (_check_decoder_options, _causal_lm_metrics),
    SpanLM: (_check_decoder_options, _span_metrics),
}


@torch.no_grad()
def evaluate(args: EvalArguments) -> dict[str, Any]:
    """Score a trained model on contiguous windows and write the result as JSON.

    Every metric is computed per window and reported as the mean over windows with a 95%
    bootstrap interval. See `docs/training.md` for the schema.

    Args:
        args: Settings.

    Returns:
        The result that was written to `args.output_file`.
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.manual_seed(args.seed)
    model = AutoModelForCausalLM.from_pretrained(args.model_path, device_map=device).eval()
    check_arguments, per_window_metrics = METRICS[type(model)]
    check_arguments(args)
    length = model.config.get_text_config().max_position_embeddings
    generation_metrics = None
    if args.generation is not None:
        if type(model) not in GENERATORS:
            raise ValueError(f'generation scores language models, not {type(model).__name__}')
        evaluator = AutoModelForCausalLM.from_pretrained(args.generation.evaluator_path, device_map=device).eval()
        if not isinstance(evaluator, StaticLMForCausalLM):
            raise ValueError(f'generation.evaluator_path must hold a static_lm model, got {type(evaluator).__name__}')
        end = args.generation.prefix_length + args.generation.num_tokens
        evaluator_length = evaluator.config.get_text_config().max_position_embeddings
        if end > min(length, evaluator_length):
            # The reference continuation comes from the same window, and the evaluator reads the whole of it.
            raise ValueError(
                f'generation.prefix_length + num_tokens is {end}, but the windows hold {length} tokens and the '
                f'evaluator has max_position_embeddings={evaluator_length}'
            )
        generation_metrics = partial(GENERATORS[type(model)], model, evaluator, gen=args.generation)
    dataset = ContiguousWindowDataset(args.eval_file, length, args.max_windows)
    per_window: dict[str, list[torch.Tensor]] = {}
    for batch in DataLoader(dataset, batch_size=args.batch_size):
        input_ids = batch['input_ids'].to(device)
        with _autocast(device, args.bf16):
            metrics_of_batch = per_window_metrics(model, input_ids, args)
            if generation_metrics is not None:
                metrics_of_batch = chain(metrics_of_batch, generation_metrics(input_ids))
            for name, values in metrics_of_batch:
                per_window.setdefault(name, []).append(values.float().cpu())
    metrics = {
        name: bootstrap_interval(torch.cat(chunks).numpy(), args.bootstrap_samples, args.seed)
        for name, chunks in per_window.items()
    }
    result = {
        'model_path': args.model_path,
        'eval_file': str(args.eval_file),
        'num_windows': len(dataset),
        'window_length': length,
        'device': torch.cuda.get_device_name(device) if device.type == 'cuda' else 'cpu',
        'metrics': metrics,
    }
    args.output_file.parent.mkdir(parents=True, exist_ok=True)
    args.output_file.write_text(json.dumps(result, indent=2))
    logger.info(json.dumps({name: round(m['mean'], 4) for name, m in metrics.items()}))
    return result


def main(config_file_path: str | Path | None = None, **kwargs: Any) -> None:
    """Evaluate from a config file plus command-line overrides."""
    evaluate(EvalArguments.model_validate(load_cli_config(config_file_path, **kwargs)))


def cli() -> None:
    configure_cli_logging()
    fire.Fire(main)
