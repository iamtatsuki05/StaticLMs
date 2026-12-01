"""How a causal language model turns its final hidden states into scores over the vocabulary."""

from enum import StrEnum

import torch
import torch.nn.functional as F
from torch import nn


class OutputEmbedding(StrEnum):
    """Names of the output layers."""

    LEARNED = 'learned'
    STATIC = 'static'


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
