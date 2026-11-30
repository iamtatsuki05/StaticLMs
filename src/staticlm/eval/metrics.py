from collections import Counter
from itertools import pairwise

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import bootstrap


def bootstrap_interval(values: np.ndarray, num_samples: int = 1000, seed: int = 0) -> dict[str, float]:
    """Mean and 95% percentile bootstrap interval, resampling whole evaluation windows.

    Args:
        values: One value per window.
        num_samples: Bootstrap resamples.
        seed: Seed of the resampling generator.

    Returns:
        `{"mean", "ci_low", "ci_high"}`.
    """
    values = np.asarray(values, dtype=np.float64)
    if len(values) == 1:
        # scipy rejects a single observation; every resample of one window is that window, as in the prototype.
        return {'mean': float(values[0]), 'ci_low': float(values[0]), 'ci_high': float(values[0])}
    interval = bootstrap(
        (values,),
        np.mean,
        n_resamples=num_samples,
        confidence_level=0.95,
        method='percentile',
        vectorized=True,
        rng=np.random.default_rng(seed),
    ).confidence_interval
    return {'mean': float(values.mean()), 'ci_low': float(interval.low), 'ci_high': float(interval.high)}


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


def quarter_means(per_token: torch.Tensor) -> list[torch.Tensor]:
    """Split positions into four nearly equal parts and average each per window.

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


def distinct_ratio(tokens: torch.Tensor) -> torch.Tensor:
    """Fraction of distinct tokens in each row.

    Args:
        tokens: `(B, T)` token ids.

    Returns:
        `(B,)` ratios in (0, 1].
    """
    return torch.tensor([len(set(row)) / len(row) for row in tokens.tolist()])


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
