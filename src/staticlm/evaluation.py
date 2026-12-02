"""Score a language model on blocks of text: per-block metrics, each reported as its mean over the blocks with a 95%
bootstrap interval (`evaluate_language_model`, used by `staticlm-eval`)."""

from collections.abc import Callable, Iterator
from functools import partial
from itertools import chain
from typing import Any, TypedDict

import numpy as np
import torch
import torch.nn.functional as F
from pydantic import BaseModel, ConfigDict, Field
from torch.utils.data import DataLoader
from transformers import PreTrainedModel, default_data_collator

from staticlm import __version__
from staticlm.data_collator import PackedCausalLMCollator
from staticlm.models.static_lm.modeling_static_lm import StaticLMForCausalLM

PerBlockMetrics = Iterator[tuple[str, torch.Tensor]]
"""What a metric function yields: `(name, (B,) values)`, one value per block."""


class Interval(TypedDict):
    """The mean of a metric over the blocks and its 95% percentile bootstrap interval."""

    mean: float
    ci_low: float
    ci_high: float


class EvaluationResult(BaseModel):
    """What `evaluate_language_model` measured, and what `staticlm-eval` writes as JSON.

    The data fields (`dataset_name`, `dataset_config_name`, `validation_file`, `packing_strategy`) say how the blocks
    were made, which only the caller knows: `evaluate_language_model` leaves them unset and `staticlm-eval` fills them.
    """

    model_config = ConfigDict(frozen=True, extra='forbid')

    model_name_or_path: str | None = Field(
        description='Where the model was loaded from; unset for a model built in memory.'
    )
    dataset_name: str | None = None
    dataset_config_name: str | None = None
    validation_file: str | None = None
    num_blocks: int = Field(description='Blocks scored. A packed row without a scored token is not counted.')
    block_size: int = Field(
        description='Tokens per block: the longest row scored, or the configured block_size in staticlm-eval.'
    )
    device: str = Field(description='The GPU name, or the device type.')
    staticlm_version: str
    metrics: dict[str, Interval]
    packing_strategy: str | None = Field(default=None, exclude_if=lambda value: value is None)
    packing_mask_document_starts: bool | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
        description='Set for packed rows, whose ce is scored within each text and not comparable with that of blocks.',
    )


def bootstrap_interval(values: np.ndarray, num_samples: int = 1000, seed: int = 0) -> Interval:
    """Mean and 95% percentile bootstrap interval, resampling whole evaluation blocks.

    Args:
        values: One value per block.
        num_samples: Bootstrap resamples.
        seed: Seed of the resampling generator.

    Returns:
        `{"mean", "ci_low", "ci_high"}`.
    """
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 1 or len(values) == 0:
        raise ValueError(f'values must be a non-empty 1-D array with one value per block, got shape {values.shape}')
    resampled = values[np.random.default_rng(seed).integers(0, len(values), (num_samples, len(values)))]
    ci_low, ci_high = np.percentile(resampled.mean(axis=-1), [2.5, 97.5])
    return {'mean': float(values.mean()), 'ci_low': float(ci_low), 'ci_high': float(ci_high)}


def token_cross_entropy(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Per-token cross-entropy.

    Args:
        logits: `(B, T, V)` scores.
        labels: `(B, T)` target ids.

    Returns:
        `(B, T)` float32 losses.
    """
    B, T, V = logits.shape
    return F.cross_entropy(logits.float().reshape(-1, V), labels.reshape(-1), reduction='none').view(B, T)


def distinct_ratio(tokens: torch.Tensor) -> torch.Tensor:
    """Fraction of distinct tokens in each row.

    Args:
        tokens: `(B, T)` token ids.

    Returns:
        `(B,)` ratios in (0, 1].
    """
    return torch.tensor([len(set(row)) / len(row) for row in tokens.tolist()])


def continuation_metrics(
    label: str,
    tokens: torch.Tensor,
    reference: torch.Tensor,
    evaluator: StaticLMForCausalLM,
    prefix_length: int,
    max_new_tokens: int,
) -> PerBlockMetrics:
    """Score the `max_new_tokens` tokens after the first `prefix_length` of each row of `tokens`.

    Yields `<label>/nll` (the evaluator's cross-entropy on the new tokens), `<label>/distinct` and, unless `label` is
    `gold`, `<label>/match_gold` (the fraction of new tokens equal to `reference` at the same position).
    """
    end = prefix_length + max_new_tokens
    # The evaluator scores in float32 even under bf16, as flow.py's nll() did outside autocast.
    with torch.autocast(tokens.device.type, enabled=False):
        logits = evaluator(tokens[:, :end]).logits
    assert logits is not None
    new = slice(prefix_length, end)
    yield f'{label}/nll', token_cross_entropy(logits[:, prefix_length - 1 : end - 1], tokens[:, new]).mean(dim=1)
    yield f'{label}/distinct', distinct_ratio(tokens[:, new])
    if label != 'gold':
        yield f'{label}/match_gold', (tokens[:, new] == reference[:, new]).float().mean(dim=1)


def causal_lm_metrics(model: PreTrainedModel, input_ids: torch.Tensor) -> PerBlockMetrics:
    """`ce`, the mean cross-entropy of each block's next tokens. The first token of a block is not scored."""
    logits = model(input_ids).logits
    assert logits is not None
    yield 'ce', token_cross_entropy(logits[:, :-1], input_ids[:, 1:]).mean(dim=1)


def _scored_rows(batch: dict[str, torch.Tensor]) -> torch.Tensor:
    # A row of one-token texts, whose only tokens start a text, has no scored token and no mean.
    return (batch['labels'][:, 1:] != -100).any(dim=1)


def _packed_causal_lm_metrics(model: StaticLMForCausalLM, batch: dict[str, torch.Tensor]) -> PerBlockMetrics:
    """`ce` of each packed row that has a scored token (`_scored_rows`): the mean over the tokens its `labels` score,
    each predicted within its own text."""
    logits = model(batch['input_ids'], document_ids=batch['document_ids']).logits
    assert logits is not None
    labels = batch['labels'][:, 1:]
    scored = labels != -100
    losses = token_cross_entropy(logits[:, :-1], labels)  # 0 at the labels -100
    rows = _scored_rows(batch)
    yield 'ce', losses.sum(dim=1)[rows] / scored.sum(dim=1)[rows]


def _device_name(device: torch.device) -> str:
    return torch.cuda.get_device_name(device) if device.type == 'cuda' else device.type


@torch.no_grad()
def evaluate_language_model(
    model: PreTrainedModel,
    dataset: Any,
    *,
    batch_size: int = 256,
    bootstrap_samples: int = 1000,
    seed: int = 0,
    collate_fn: Callable[[list[Any]], dict[str, torch.Tensor]] | None = None,
    generation: Callable[[torch.Tensor], PerBlockMetrics] | None = None,
    metrics: Callable[[torch.Tensor], PerBlockMetrics] | None = None,
) -> EvaluationResult:
    """Score `model` on the blocks of `dataset`, in order, on the model's device.

    Every metric is computed per block and reported as the mean over the blocks with a 95% bootstrap interval that
    resamples whole blocks. Run it under `torch.autocast` to score in lower precision.

    Args:
        model: A causal language model in eval mode.
        dataset: Rows with `input_ids`: equal-length blocks (`staticlm.data.tokenize_into_blocks`), or, with
            `PackedCausalLMCollator`, packed rows. Anything `torch.utils.data.DataLoader` reads.
        batch_size: Blocks per forward pass.
        bootstrap_samples: Resamples for the intervals.
        seed: Seed of `torch` during the run (sampling in `generation`) and of the resampling. The caller's random
            state is restored afterwards.
        collate_fn: Batches the rows; `transformers.default_data_collator` when unset. A `PackedCausalLMCollator`
            scores the packed rows of a `static_lm` model, each token within its own text.
        generation: More metrics of each batch of blocks `(B, T)`, such as those of text generated from their starts.
        metrics: The metrics of each batch of blocks `(B, T)`; `causal_lm_metrics` of `model` when unset.

    Returns:
        The metrics, with `model_name_or_path` from `model.name_or_path` and the data fields unset.

    Raises:
        ValueError: The model is in training mode; `dataset` holds no block to score; packed rows come without a
            `PackedCausalLMCollator`, or with `generation`, with `metrics` or for a model that is not
            `StaticLMForCausalLM`.
    """
    packer = collate_fn if isinstance(collate_fn, PackedCausalLMCollator) else None
    score: Callable[[dict[str, torch.Tensor]], PerBlockMetrics]
    if packer is not None:
        if not isinstance(model, StaticLMForCausalLM):
            raise ValueError(f'packing supports static_lm models, not {type(model).__name__}')
        model.model.check_packing()
        if generation is not None:
            raise ValueError('generation continues one text from a block, which a packed row is not; unset packing')
        if metrics is not None:
            raise ValueError('packed rows are scored on their ce alone; unset metrics')
        score = partial(_packed_causal_lm_metrics, model)
    else:
        block_metrics = metrics or partial(causal_lm_metrics, model)

        def score(batch: dict[str, torch.Tensor]) -> PerBlockMetrics:
            if 'document_ids' in batch:
                raise ValueError('packed rows are scored with a PackedCausalLMCollator as collate_fn')
            return block_metrics(batch['input_ids'])

    if model.training:
        raise ValueError('the model is in training mode, which would score it with dropout; call model.eval()')
    num_blocks, block_size = 0, 0
    per_block: dict[str, list[torch.Tensor]] = {}
    # The seed is the caller's for this run only: the global generators go back to their state afterwards.
    with torch.random.fork_rng(devices=[model.device] if model.device.type == 'cuda' else []):
        torch.manual_seed(seed)
        for batch in DataLoader(dataset, batch_size=batch_size, collate_fn=collate_fn or default_data_collator):
            batch = {name: values.to(model.device) for name, values in batch.items()}
            input_ids = batch['input_ids']
            num_blocks += int(_scored_rows(batch).sum()) if packer is not None else len(input_ids)
            block_size = max(block_size, input_ids.shape[1])
            metrics_of_batch = score(batch)
            if generation is not None:
                metrics_of_batch = chain(metrics_of_batch, generation(input_ids))
            for name, values in metrics_of_batch:
                per_block.setdefault(name, []).append(values.float().cpu())
    if not num_blocks:
        raise ValueError('the dataset holds no block to score')
    return EvaluationResult(
        model_name_or_path=model.name_or_path or None,
        num_blocks=num_blocks,
        block_size=block_size,
        device=_device_name(model.device),
        staticlm_version=__version__,
        metrics={
            name: bootstrap_interval(torch.cat(chunks).numpy(), bootstrap_samples, seed)
            for name, chunks in per_block.items()
        },
        packing_mask_document_starts=packer.mask_document_starts if packer is not None else None,
    )
