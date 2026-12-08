"""Evaluate causal language models on token blocks, reporting each metric's mean and 95% bootstrap confidence interval
(`evaluate_language_model`, used by `staticlms eval`)."""

from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from functools import partial
from typing import TYPE_CHECKING, Any, TypedDict, cast

import datasets
import numpy as np
import torch
import torch.nn.functional as F
from pydantic import BaseModel, ConfigDict, Field
from torch.utils.data import DataLoader
from torch.utils.data import Dataset as TorchDataset
from transformers import PreTrainedModel, default_data_collator

from staticlms import __version__
from staticlms.data_collator import PackedCausalLMCollator
from staticlms.models.static_lm.modeling_static_lm import StaticLMForCausalLM, require_packing_support

if TYPE_CHECKING:
    # For the type alias only: docs/conf.py parses every imported staticlms module to document a variable, and
    # Sphinx's parser fails on staticlms.data (an f-string in a Field).
    from staticlms.data import JoinedBlocks

PerBlockMetrics = Iterator[tuple[str, torch.Tensor]]
"""What a metric function yields: `(name, (B,) values)`, one value per block."""


class Interval(TypedDict):
    """The mean of a metric over the blocks and its 95% percentile bootstrap interval."""

    mean: float
    ci_low: float
    ci_high: float


class EvaluationResult(BaseModel):
    """Evaluation summary returned by `evaluate_language_model` and serialized as JSON by `staticlms eval`.

    Dataset provenance fields (`dataset_name`, `dataset_config_name`, `validation_file`, `validation_blocks`, and
    `packing_strategy`) remain `None` when returned directly by `evaluate_language_model` and are populated by
    `staticlms eval`.

    Args:
        model_name_or_path (`str` or `None`):
            Source checkpoint path or Hub repository ID, or `None` for an in-memory model.
        dataset_name (`str`, *optional*):
            Dataset identifier passed to `datasets.load_dataset`, if any.
        dataset_config_name (`str`, *optional*):
            Configuration name of `dataset_name`, if any.
        validation_file (`str`, *optional*):
            Validation file path or URI, if any.
        validation_blocks (`list[str]`, *optional*):
            Token block directories evaluated in order; omitted from JSON when evaluating raw text.
        join_token_blocks (`bool`, *optional*):
            `True` when consecutive stored blocks from `validation_blocks` were joined; omitted from JSON otherwise.
        num_blocks (`int`):
            Number of evaluated blocks (packed rows with zero scored tokens are excluded).
        block_size (`int`):
            Tokens per block (maximum row length evaluated, or configured `block_size` in `staticlms eval`).
        device (`str`):
            CUDA device name or PyTorch device type.
        staticlm_version (`str`):
            Installed `staticlms` version used for evaluation.
        metrics (`dict[str, dict[str, float]]`):
            Mapping from metric name (such as `ce`) to `{'mean', 'ci_low', 'ci_high'}` over blocks (95% percentile
            bootstrap interval). When `backend` is set, includes `decode_step_ms` (mean and interval over batches).
        packing_strategy (`str`, *optional*):
            Document packing strategy used (`'bfd_split'` or `'bfd'`); omitted from JSON when evaluating fixed blocks.
        packing_mask_document_starts (`bool`, *optional*):
            Recorded for packed rows (`ce` is computed intra-document and is not directly comparable to fixed-block
            `ce`).
        backend (`str`, *optional*):
            `StaticLMGenerator` backend name used for step-by-step cached CPU evaluation (`staticlms eval --backend`);
            omitted from JSON for standard full-sequence forward passes.
        backend_settings (`dict[str, int | str | bool]`, *optional*):
            Backend keyword settings passed (such as `num_threads` and `quantize`); omitted without `backend`.
        backend_batch_size (`int`, *optional*):
            Blocks per batch timed by `decode_step_ms`; omitted without `backend`.
        backend_num_threads (`int`, *optional*):
            Intra-op thread count used by the backend (`torch.get_num_threads()` for `torch`, session
            `intra_op_num_threads` for `onnx`, where `0` denotes ONNX Runtime default threading); omitted without
            `backend` or when unreported.
    """

    model_config = ConfigDict(frozen=True, extra='forbid')

    model_name_or_path: str | None = Field(
        description='Source checkpoint path or Hub repository ID, or null for an in-memory model.'
    )
    dataset_name: str | None = Field(
        default=None, description='Dataset identifier passed to datasets.load_dataset, if any.'
    )
    dataset_config_name: str | None = Field(default=None, description='Configuration name of dataset_name, if any.')
    validation_file: str | None = Field(default=None, description='Validation text file path or URI, if any.')
    validation_blocks: list[str] | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
        description='Token block directories evaluated in order; omitted from JSON when evaluating raw text.',
    )
    join_token_blocks: bool | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
        description='True when consecutive stored blocks from validation_blocks were joined; omitted otherwise.',
    )
    num_blocks: int = Field(description='Number of evaluated blocks (packed rows without scored tokens are excluded).')
    block_size: int = Field(
        description='Tokens per block: longest row evaluated, or configured block_size in staticlms eval.'
    )
    device: str = Field(description='CUDA GPU name or PyTorch device type.')
    staticlm_version: str = Field(description='staticlms version used to compute the result.')
    metrics: dict[str, Interval] = Field(
        description='Metrics keyed by name (such as ce), each with its mean over blocks and 95% bootstrap interval. '
        'With backend, includes decode_step_ms, the time of one step of a batch, with mean and interval over batches.'
    )
    packing_strategy: str | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
        description='Document packing strategy used; omitted from JSON when evaluating fixed-length blocks.',
    )
    packing_mask_document_starts: bool | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
        description='Set for packed rows, where ce is computed within each document rather than across blocks.',
    )
    backend: str | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
        description='Generation backend used for step-by-step cached evaluation; omitted for full-sequence forward.',
    )
    backend_settings: dict[str, int | str | bool] | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
        description='Backend settings passed (such as num_threads and quantize); omitted without backend.',
    )
    backend_batch_size: int | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
        description='Blocks per batch timed by decode_step_ms; omitted without backend.',
    )
    backend_num_threads: int | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
        description='Intra-op thread count used by the backend (torch.get_num_threads() for torch, session '
        'intra_op_num_threads for onnx, where 0 means ONNX Runtime default threading); omitted without backend.',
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


def _next_token_cross_entropy(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """`(B, T - 1)` cross-entropy of `logits[:, t]` against `labels[:, t + 1]`, as
    `token_cross_entropy(logits[:, :-1], labels[:, 1:])`.

    The labels are shifted rather than the logits: `logits[:, :-1]` is not contiguous, so flattening it would copy the
    `(B, T - 1, V)` logits. The last position is scored against -100 and dropped.
    """
    losses = token_cross_entropy(logits, F.pad(labels[:, 1:], (0, 1), value=-100))
    return losses[:, :-1]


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

    Raises:
        ValueError: `tokens` has fewer than `prefix_length + max_new_tokens` columns, as `generate` returns when every
            row stopped at an end token.
    """
    end = prefix_length + max_new_tokens
    if tokens.shape[1] < end:
        raise ValueError(
            f'{label}: the rows hold {tokens.shape[1]} tokens, fewer than prefix_length + max_new_tokens = {end}; '
            'a generation that stops a row at an end token returns fewer'
        )
    # Score in float32 even when the evaluated model runs under bf16 autocast so evaluator NLL stays consistent.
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
    logits = model(input_ids, use_cache=False).logits
    assert logits is not None
    yield 'ce', _next_token_cross_entropy(logits, input_ids).mean(dim=1)


def _scored_rows(batch: dict[str, torch.Tensor]) -> torch.Tensor:
    # A row of one-token texts, whose only tokens start a text, has no scored token and no mean.
    return (batch['labels'][:, 1:] != -100).any(dim=1)


def _packed_causal_lm_metrics(model: StaticLMForCausalLM, batch: dict[str, torch.Tensor]) -> PerBlockMetrics:
    """`ce` of each packed row that has a scored token (`_scored_rows`): the mean over the tokens its `labels` score,
    each predicted within its own text."""
    logits = model(batch['input_ids'], document_ids=batch['document_ids'], use_cache=False).logits
    assert logits is not None
    scored = batch['labels'][:, 1:] != -100
    losses = _next_token_cross_entropy(logits, batch['labels'])  # 0 at the labels -100
    rows = _scored_rows(batch)
    yield 'ce', losses.sum(dim=1)[rows] / scored.sum(dim=1)[rows]


def _device_name(device: torch.device) -> str:
    return torch.cuda.get_device_name(device) if device.type == 'cuda' else device.type


class NoBlocksError(ValueError):
    """`evaluate_language_model` found no block to score."""


type Rows = Sequence[Mapping[str, Any]] | datasets.Dataset | datasets.IterableDataset | JoinedBlocks


def _checking_collator(
    data_collator: Callable[[list[Any]], dict[str, torch.Tensor]], packed: bool
) -> Callable[[list[Any]], dict[str, torch.Tensor]]:
    """`data_collator` behind checks of the rows: mappings with `input_ids`, and, unless packed, every row as long as
    the first and at least 2 tokens long."""
    widths: set[int] = set()

    def collate(rows: list[Any]) -> dict[str, torch.Tensor]:
        for row in rows:
            if not isinstance(row, Mapping) or 'input_ids' not in row:
                raise TypeError(f'each row must be a mapping with input_ids, such as a dict, got {type(row).__name__}')
            if packed:
                continue
            widths.add(len(row['input_ids']))
            if len(widths) > 1:
                raise ValueError(
                    f'the blocks must all have one length, got {sorted(widths)} tokens; for rows of several texts '
                    'packed together, pass data_collator=PackedCausalLMCollator(tokenizer)'
                )
            if min(widths) < 2:
                raise ValueError(f'a block must hold at least 2 tokens to score the next one, got {min(widths)}')
        return data_collator(rows)

    return collate


@contextmanager
def _evaluation_state(model: PreTrainedModel, seed: int) -> Iterator[None]:
    """`model` in eval mode and `torch` seeded with `seed`, both put back afterwards: the mode of every module, and
    the CPU, CUDA and MPS generators."""
    modes = [(module, module.training) for module in model.modules()]
    try:
        # The CPU generator and those of the current accelerator (CUDA, MPS, ...); named, since torch before 2.13
        # forks CUDA's when no device_type is given.
        accelerator = torch.accelerator.current_accelerator()
        device_type = 'cuda' if accelerator is None else accelerator.type
        with torch.random.fork_rng(devices=range(torch.accelerator.device_count()), device_type=device_type):
            torch.manual_seed(seed)
            model.eval()
            yield
    finally:
        for module, training in modes:
            module.training = training


@torch.no_grad()
def evaluate_language_model(
    model: PreTrainedModel,
    dataset: Rows,
    *,
    batch_size: int = 16,
    bootstrap_samples: int = 1000,
    seed: int = 0,
    data_collator: Callable[[list[Any]], dict[str, torch.Tensor]] | None = None,
    metrics: Callable[[torch.Tensor], PerBlockMetrics] | None = None,
) -> EvaluationResult:
    """Evaluate `model` on `dataset` in sequence order on `model.device`.

    Computes per-block metric values and reports each metric's mean with a 95% percentile bootstrap interval over
    resampled blocks. Temporarily switches `model` to `eval()` mode and forks the PyTorch RNG seeded with `seed`,
    restoring module training states and RNG states before returning. Wrap the call in `torch.autocast` to evaluate in
    lower precision.

    Args:
        model (`PreTrainedModel`):
            Causal language model to evaluate.
        dataset (`Sequence[Mapping]` or `datasets.Dataset`):
            Rows containing `input_ids`: either equal-length token blocks (such as output from
            `staticlms.data.tokenize_into_blocks`) or packed document rows paired with a `PackedCausalLMCollator`. Any
            existing `labels` column is ignored.
        batch_size (`int`, *optional*, defaults to `16`):
            Number of blocks per forward pass.
        bootstrap_samples (`int`, *optional*, defaults to `1000`):
            Number of bootstrap resamples for confidence intervals.
        seed (`int`, *optional*, defaults to `0`):
            Seed for PyTorch RNG during `metrics` evaluation and for bootstrap resampling.
        data_collator (`Callable`, *optional*):
            Batch collator; defaults to `transformers.default_data_collator`. Pass a `PackedCausalLMCollator` to score
            packed document rows on a `StaticLMForCausalLM` model.
        metrics (`Callable`, *optional*):
            Custom `(B, T) -> PerBlockMetrics` callback; defaults to `causal_lm_metrics(model, input_ids)`. Yield from
            `causal_lm_metrics(model, input_ids)` inside a custom callback to retain `ce`.

    Returns:
        `EvaluationResult`: Computed metrics with `model_name_or_path` taken from `model.name_or_path` and dataset
        provenance fields left `None`.

    Raises:
        TypeError: If any row in `dataset` is not a mapping containing `input_ids`.
        ValueError: If fixed blocks vary in length or have fewer than 2 tokens; if packed rows are passed without a
            `PackedCausalLMCollator`, combined with custom `metrics`, or evaluated on a model other than
            `StaticLMForCausalLM`; or (`NoBlocksError`) if `dataset` yields zero scored blocks.
    """
    packer = data_collator if isinstance(data_collator, PackedCausalLMCollator) else None
    score: Callable[[dict[str, torch.Tensor]], PerBlockMetrics]
    if packer is not None:
        model = require_packing_support(model, StaticLMForCausalLM)
        if metrics is not None:
            raise ValueError('packed rows are scored on their ce alone; unset metrics')
        score = partial(_packed_causal_lm_metrics, model)
    else:
        block_metrics = metrics or partial(causal_lm_metrics, model)

        def score(batch: dict[str, torch.Tensor]) -> PerBlockMetrics:
            if 'document_ids' in batch:
                raise ValueError('packed rows are scored with a PackedCausalLMCollator as data_collator')
            return block_metrics(batch['input_ids'])

    with _evaluation_state(model, seed):
        return score_blocks(
            dataset,
            score,
            model_name_or_path=model.name_or_path or None,
            device=model.device,
            batch_size=batch_size,
            bootstrap_samples=bootstrap_samples,
            seed=seed,
            data_collator=data_collator,
        )


@torch.no_grad()
def score_blocks(
    dataset: Rows,
    score: Callable[[dict[str, torch.Tensor]], PerBlockMetrics],
    *,
    model_name_or_path: str | None,
    device: torch.device,
    batch_size: int,
    bootstrap_samples: int,
    seed: int,
    data_collator: Callable[[list[Any]], dict[str, torch.Tensor]] | None = None,
) -> EvaluationResult:
    """The result of the metrics that `score` yields for each batch of `dataset`, moved to `device`: the part of
    `evaluate_language_model` that needs no model, for scores that come from elsewhere, such as a generation backend
    (`staticlms eval --backend`).

    Args:
        dataset: Rows with `input_ids`, as `evaluate_language_model` takes them.
        score: The metrics of a batch, a dict of `(B, T)` tensors, each yielded as a name and `(B,)` values.
        model_name_or_path: Recorded in the result.
        device: Where the batches go, recorded in the result.
        batch_size, bootstrap_samples, seed, data_collator: As in `evaluate_language_model`.

    Raises:
        NoBlocksError: `dataset` holds no block to score.
    """
    packer = data_collator if isinstance(data_collator, PackedCausalLMCollator) else None
    collate = _checking_collator(data_collator or default_data_collator, packed=packer is not None)
    # DataLoader reads any sequence or iterable of rows, but its annotation names torch's Dataset alone.
    loader = DataLoader(cast('TorchDataset[Any]', dataset), batch_size=batch_size, collate_fn=collate)
    num_blocks, block_size = 0, 0
    per_block: dict[str, list[torch.Tensor]] = {}
    for batch in loader:
        batch = {name: values.to(device) for name, values in batch.items()}
        input_ids = batch['input_ids']
        num_blocks += int(_scored_rows(batch).sum()) if packer is not None else len(input_ids)
        block_size = max(block_size, input_ids.shape[1])
        for name, values in score(batch):
            per_block.setdefault(name, []).append(values.float().cpu())
    if not num_blocks:
        raise NoBlocksError('the dataset holds no block to score')
    return EvaluationResult(
        model_name_or_path=model_name_or_path,
        num_blocks=num_blocks,
        block_size=block_size,
        device=_device_name(device),
        staticlm_version=__version__,
        metrics={
            name: bootstrap_interval(torch.cat(chunks).numpy(), bootstrap_samples, seed)
            for name, chunks in per_block.items()
        },
        packing_mask_document_starts=packer.mask_document_starts if packer is not None else None,
    )
