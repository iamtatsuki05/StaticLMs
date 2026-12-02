from collections.abc import Iterator

import numpy as np
import torch
import torch.nn.functional as F

from staticlm.models.static_lm.modeling_static_lm import StaticLMForCausalLM

PerBlockMetrics = Iterator[tuple[str, torch.Tensor]]
"""What a metric function yields: `(name, (B,) values)`, one value per block."""


def bootstrap_interval(values: np.ndarray, num_samples: int = 1000, seed: int = 0) -> dict[str, float]:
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
