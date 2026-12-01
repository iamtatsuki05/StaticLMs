"""How `StaticLMForCausalLM` turns its final hidden states into scores over the vocabulary.

Every module is built from `(vocab_size, embedding_size, hidden_size)` and maps hidden states `(B, T, H)` and the
static table `(V, D)` to logits `(B, T, V)`. Adding a mode is one entry in `OUTPUT_EMBEDDINGS`.
"""

from collections.abc import Callable
from enum import StrEnum

import torch
import torch.nn.functional as F
from torch import nn


class OutputEmbedding(StrEnum):
    """Names of the registered output layers."""

    LEARNED = 'learned'
    STATIC = 'static'


class LearnedOutput(nn.Linear):
    """A learned matrix and bias: the ordinary language model output."""

    def __init__(self, vocab_size: int, embedding_size: int, hidden_size: int) -> None:
        super().__init__(hidden_size, vocab_size)

    def forward(self, hidden: torch.Tensor, static_table: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        """`(B, T, V)` logits of the hidden states `(B, T, H)`. `static_table` is unused."""
        return super().forward(hidden)


class StaticOutput(nn.Module):
    """Scores against the fixed static rows: `logits = E P h + b`.

    Only the map `P` from the model width to the static width and the per-token bias `b` are trained, so the
    output layer has `embedding_size * hidden_size + embedding_size + vocab_size` trained values instead of the
    `vocab_size * hidden_size + vocab_size` of a learned layer. No separate scale is needed: `P` sets it.

    Args:
        vocab_size: Rows of the static table.
        embedding_size: Width of the static table.
        hidden_size: Model width.
    """

    def __init__(self, vocab_size: int, embedding_size: int, hidden_size: int) -> None:
        super().__init__()
        self.proj = nn.Linear(hidden_size, embedding_size)
        self.bias = nn.Parameter(torch.zeros(vocab_size))

    def forward(self, hidden: torch.Tensor, static_table: torch.Tensor) -> torch.Tensor:
        """Project the states to the static width and take inner products with every row.

        Args:
            hidden: `(B, T, H)` final hidden states.
            static_table: `(V, D)` static table.

        Returns:
            `(B, T, V)` logits.
        """
        return F.linear(self.proj(hidden), static_table, self.bias)


OUTPUT_EMBEDDINGS: dict[OutputEmbedding, Callable[[int, int, int], nn.Module]] = {
    OutputEmbedding.LEARNED: LearnedOutput,
    OutputEmbedding.STATIC: StaticOutput,
}
