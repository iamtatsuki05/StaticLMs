"""Score a language model on blocks of text: per-block metrics, each reported as its mean over the blocks with a 95%
bootstrap interval (`evaluate_language_model`, used by `staticlm eval`)."""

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

from staticlm import __version__
from staticlm.data_collator import PackedCausalLMCollator
from staticlm.models.static_lm.modeling_static_lm import StaticLMForCausalLM, require_packing_support

if TYPE_CHECKING:
    # For the type alias only: docs/conf.py parses every imported staticlm module to document a variable, and
    # Sphinx's parser fails on staticlm.data (an f-string in a Field).
    from staticlm.data import JoinedBlocks

PerBlockMetrics = Iterator[tuple[str, torch.Tensor]]
"""What a metric function yields: `(name, (B,) values)`, one value per block."""


class Interval(TypedDict):
    """The mean of a metric over the blocks and its 95% percentile bootstrap interval."""

    mean: float
    ci_low: float
    ci_high: float


class EvaluationResult(BaseModel):
    """What `evaluate_language_model` measured, and what `staticlm eval` writes as JSON.

    The data fields (`dataset_name`, `dataset_config_name`, `validation_file`, `validation_blocks`,
    `packing_strategy`) say how the blocks were made, which only the caller knows: `evaluate_language_model` leaves
    them unset and `staticlm eval` fills them.

    Args:
        model_name_or_path (`str` or `None`):
            Where the model was loaded from; unset for a model built in memory.
        dataset_name (`str`, *optional*):
            The dataset the blocks were cut from, if any.
        dataset_config_name (`str`, *optional*):
            The configuration of `dataset_name`, if any.
        validation_file (`str`, *optional*):
            The file the blocks were cut from, if any.
        validation_blocks (`list[str]`, *optional*):
            The token block directories the blocks were read from, in order; left out of the JSON for text.
        join_token_blocks (`bool`, *optional*):
            Set when each block joined consecutive blocks of `validation_blocks`; left out of the JSON otherwise.
        num_blocks (`int`):
            Blocks scored. A packed row without a scored token is not counted.
        block_size (`int`):
            Tokens per block: the longest row scored, or the configured `block_size` in `staticlm eval`.
        device (`str`):
            The GPU name, or the device type.
        staticlm_version (`str`):
            The `staticlm` version that scored the model.
        metrics (`dict[str, dict[str, float]]`):
            Each metric by name, such as `ce`: its `mean` over the blocks and 95% bootstrap interval (`ci_low`,
            `ci_high`). With `backend`, `decode_step_ms`, the time of one step of a batch, has its mean and interval
            over the batches instead.
        packing_strategy (`str`, *optional*):
            How the texts were packed into rows; left out of the JSON for blocks.
        packing_mask_document_starts (`bool`, *optional*):
            Set for packed rows, whose `ce` is scored within each text and not comparable with that of blocks.
        backend (`str`, *optional*):
            The generation backend that scored the blocks, one token at a time with its cache (`staticlm eval
            --backend`); left out of the JSON for the model's full forward.
        backend_settings (`dict[str, int | str | bool]`, *optional*):
            The backend's settings that were given, such as `num_threads` and `quantize`; left out of the JSON
            without `backend`.
        backend_batch_size (`int`, *optional*):
            Blocks per batch, whose step `decode_step_ms` times; left out of the JSON without `backend`.
        backend_num_threads (`int`, *optional*):
            The thread count the backend ran with: `torch.get_num_threads()` for `torch`, the session's
            `intra_op_num_threads` for `onnx` (0 for ONNX Runtime's own default); left out of the JSON without
            `backend`, or for a backend that does not report one.
    """

    model_config = ConfigDict(frozen=True, extra='forbid')

    model_name_or_path: str | None = Field(
        description='Where the model was loaded from; unset for a model built in memory.'
    )
    dataset_name: str | None = Field(default=None, description='The dataset the blocks were cut from, if any.')
    dataset_config_name: str | None = Field(default=None, description='The configuration of dataset_name, if any.')
    validation_file: str | None = Field(default=None, description='The file the blocks were cut from, if any.')
    validation_blocks: list[str] | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
        description='The token block directories the blocks were read from, in order; left out of the JSON for text.',
    )
    join_token_blocks: bool | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
        description='Set when each block joined consecutive blocks of validation_blocks; left out of the JSON '
        'otherwise.',
    )
    num_blocks: int = Field(description='Blocks scored. A packed row without a scored token is not counted.')
    block_size: int = Field(
        description='Tokens per block: the longest row scored, or the configured block_size in staticlm eval.'
    )
    device: str = Field(description='The GPU name, or the device type.')
    staticlm_version: str = Field(description='The staticlm version that scored the model.')
    metrics: dict[str, Interval] = Field(
        description='Each metric by name, such as ce: its mean over the blocks and 95% bootstrap interval. With '
        'backend, decode_step_ms, the time of one step of a batch, has its mean and interval over the batches.'
    )
    packing_strategy: str | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
        description='How the texts were packed into rows; left out of the JSON for blocks.',
    )
    packing_mask_document_starts: bool | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
        description='Set for packed rows, whose ce is scored within each text and not comparable with that of blocks.',
    )
    backend: str | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
        description='The generation backend that scored the blocks, one token at a time with its cache; left out of '
        "the JSON for the model's full forward.",
    )
    backend_settings: dict[str, int | str | bool] | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
        description="The backend's settings that were given, such as num_threads and quantize; left out of the JSON "
        'without backend.',
    )
    backend_batch_size: int | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
        description='Blocks per batch, whose step decode_step_ms times; left out of the JSON without backend.',
    )
    backend_num_threads: int | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
        description='The thread count the backend ran with: torch.get_num_threads() for torch, the session '
        "intra_op_num_threads for onnx (0 for ONNX Runtime's own default); left out of the JSON without backend.",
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
    seed: int = 42,
    data_collator: Callable[[list[Any]], dict[str, torch.Tensor]] | None = None,
    metrics: Callable[[torch.Tensor], PerBlockMetrics] | None = None,
) -> EvaluationResult:
    """Score `model` on the blocks of `dataset`, in order, on the model's device.

    Every metric is computed per block and reported as the mean over the blocks with a 95% bootstrap interval that
    resamples whole blocks. Run it under `torch.autocast` to score in lower precision. The model is scored in eval
    mode, and its modes and the random state of `torch` are put back afterwards.

    Args:
        model (`PreTrainedModel`):
            A causal language model.
        dataset (`Sequence[Mapping]` or `datasets.Dataset`):
            Rows with `input_ids`, such as a list of dicts or a `datasets.Dataset`: blocks of one length (as
            `staticlm.data.tokenize_into_blocks` cuts them), or, with a `PackedCausalLMCollator`, packed rows. A
            `labels` column is not read.
        batch_size (`int`, *optional*, defaults to `16`):
            Blocks per forward pass.
        bootstrap_samples (`int`, *optional*, defaults to `1000`):
            Resamples for the intervals.
        seed (`int`, *optional*, defaults to `42`):
            Seed of `torch` during the run (sampling in `metrics`) and of the resampling; the default is `staticlm
            eval`'s, which is `TrainingArguments.seed`'s.
        data_collator (`Callable`, *optional*):
            Batches the rows; `transformers.default_data_collator` when unset. A `PackedCausalLMCollator` scores the
            packed rows of a `static_lm` model, each token within its own text.
        metrics (`Callable`, *optional*):
            The metrics of each batch of blocks `(B, T)`; `causal_lm_metrics` of `model` when unset. To add to the
            cross-entropy, yield from `causal_lm_metrics(model, input_ids)` first.

    Returns:
        `EvaluationResult`: The metrics, with `model_name_or_path` from `model.name_or_path` and the data fields
        unset.

    Raises:
        TypeError: A row is not a mapping with `input_ids`.
        ValueError: Blocks of different lengths or of fewer than 2 tokens; packed rows without a
            `PackedCausalLMCollator`, or with `metrics` or for a model that is not `StaticLMForCausalLM`. Its subclass
            `staticlm.evaluation.NoBlocksError`: `dataset` holds no block to score.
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
    (`staticlm eval --backend`).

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
