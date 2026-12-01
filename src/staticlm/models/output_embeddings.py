"""How the language model heads turn their final hidden states into scores over the vocabulary.

Every module is built from `(vocab_size, embedding_size, hidden_size, small_size)` and maps hidden states `(B, T, H)`
and the output table `(V, D)` to logits `(B, T, V)`. The output table is the model's static table, or a separate one
when `config.output_embedding_size` is set. Adding a mode is one entry in `OUTPUT_EMBEDDINGS`.

The names mirror `InputEmbedding`: an output mode scores against the rows its input namesake reads.
"""

from collections.abc import Callable
from enum import StrEnum
from functools import partial
from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import nn


class OutputEmbedding(StrEnum):
    """Names of the registered output layers."""

    LEARNED = 'learned'
    STATIC = 'static'
    STATIC_SMALL = 'static_small'
    STATIC_INIT = 'static_init'
    SMALL_ONLY = 'small_only'


TABLE_OUTPUTS = frozenset({OutputEmbedding.STATIC, OutputEmbedding.STATIC_SMALL, OutputEmbedding.STATIC_INIT})
"""Output layers that read the static rows, and so the ones a separate output table can serve."""

FIXED_ROW_OUTPUTS = frozenset({OutputEmbedding.STATIC, OutputEmbedding.STATIC_SMALL})
"""Output layers that score against the frozen static rows themselves, and so the ones whose rows
`config.output_static_unit` scales to length 1."""

SMALL_OUTPUTS = frozenset({OutputEmbedding.STATIC_SMALL, OutputEmbedding.SMALL_ONLY})
"""Output layers with a small learned table, whose width `config.output_small_size` sets."""


class OutputCost(NamedTuple):
    """What an output layer costs, for experiment reports.

    Attributes:
        trained: Trained parameters of the output layer.
        frozen: Values of the frozen static rows it scores against (the input's table when they are shared).
        macs_per_token: Multiply-accumulates per position: the projection of the hidden state, then one inner product
            per vocabulary row. Bias additions are not counted.
    """

    trained: int
    frozen: int
    macs_per_token: int


class LearnedOutput(nn.Linear):
    """A learned matrix and bias: the ordinary language model output."""

    def __init__(self, vocab_size: int, embedding_size: int, hidden_size: int, small_size: int = 0) -> None:
        super().__init__(hidden_size, vocab_size)

    def forward(self, hidden: torch.Tensor, static_table: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        """`(B, T, V)` logits of the hidden states `(B, T, H)`. `static_table` is unused."""
        return super().forward(hidden)

    def cost(self) -> OutputCost:
        """Parameters and per-token multiply-accumulates; see `OutputCost`."""
        return OutputCost(self.weight.numel() + self.out_features, 0, self.weight.numel())


class ProjectedOutput(nn.Module):
    """Scores against static rows, a small learned table, or both: `logits = [E | S] P h + b`.

    `E` `(V, D)` are the static rows of the output table, fixed (read from the model) or, with `trainable_rows`, a
    trained copy that starts equal to them. `S` `(V, small_size)` is a learned table. `P` maps the model width to the
    width of the rows, `D + small_size`, and `b` is a per-token bias. `[E | S] z` is computed as `E z_E + S z_S`, so no
    `(V, D + small_size)` table is built at every step.

    Every row a mode scores against has expected length 1 at initialization, the median row length of the static
    table, so the logits start at the same scale whatever rows a mode reads. With both parts (`static_small`), each
    part of a row carries half of that: the static part is scaled by `row_scale` = `1 / sqrt(2)` in `forward`, and the
    model's `_init_weights` (`StaticLMHeadModel`) draws `S` with standard deviation `row_scale / sqrt(small_size)`.
    It also starts the trained copy of the rows from the output table.

    Args:
        vocab_size: Rows of the output table.
        embedding_size: Width of the output table.
        hidden_size: Model width.
        small_size: Width of the learned table `S`; 0 for none.
        rows: Score against the static rows.
        trainable_rows: Read a trained copy of the static rows.
    """

    def __init__(
        self,
        vocab_size: int,
        embedding_size: int,
        hidden_size: int,
        small_size: int = 0,
        rows: bool = True,
        trainable_rows: bool = False,
    ) -> None:
        super().__init__()
        self.rows = rows
        self.proj = nn.Linear(hidden_size, (embedding_size if rows else 0) + small_size)
        self.bias = nn.Parameter(torch.zeros(vocab_size))
        self.rows_table = nn.Parameter(torch.empty(vocab_size, embedding_size)) if trainable_rows else None
        self.small = nn.Parameter(torch.empty(vocab_size, small_size)) if small_size else None
        self.row_scale = 2**-0.5 if rows and small_size else 1.0

    def forward(self, hidden: torch.Tensor, static_table: torch.Tensor) -> torch.Tensor:
        """Project the states to the width of the rows and take inner products with every row.

        Args:
            hidden: `(B, T, H)` final hidden states.
            static_table: `(V, D)` output table.

        Returns:
            `(B, T, V)` logits.
        """
        z = self.proj(hidden)
        rows = static_table if self.rows_table is None else self.rows_table
        if self.small is None:
            return F.linear(z, rows, self.bias)
        if not self.rows:
            return F.linear(z, self.small, self.bias)
        z_rows, z_small = z.split([rows.shape[1], self.small.shape[1]], dim=-1)
        # Scaling the (B, T, D) states rather than the (V, D) rows leaves the frozen table as it is and costs D per token.
        return F.linear(z_rows * self.row_scale, rows, self.bias) + F.linear(z_small, self.small)

    def cost(self) -> OutputCost:
        """Parameters and per-token multiply-accumulates; see `OutputCost`."""
        trained = sum(p.numel() for p in self.parameters() if p.requires_grad)
        width, vocab_size = self.proj.out_features, self.bias.numel()
        small_size = 0 if self.small is None else self.small.shape[1]
        frozen = vocab_size * (width - small_size) if self.rows and self.rows_table is None else 0
        return OutputCost(trained, frozen, self.proj.weight.numel() + width * vocab_size)


OUTPUT_EMBEDDINGS: dict[OutputEmbedding, Callable[[int, int, int, int], LearnedOutput | ProjectedOutput]] = {
    OutputEmbedding.LEARNED: LearnedOutput,
    OutputEmbedding.STATIC: ProjectedOutput,
    OutputEmbedding.STATIC_SMALL: ProjectedOutput,
    OutputEmbedding.STATIC_INIT: partial(ProjectedOutput, trainable_rows=True),
    OutputEmbedding.SMALL_ONLY: partial(ProjectedOutput, rows=False),
}
