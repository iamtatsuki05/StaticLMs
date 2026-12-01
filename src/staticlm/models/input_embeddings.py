"""How `StaticLMModel` turns token ids into the `inputs_embeds` of its Transformer.

Every module is built from `(vocab_size, embedding_size, hidden_size)` and maps token ids `(B, T)` and the static table
`(V, D)` to one input vector per position `(B, T, H)`. Adding a mode is one entry in `INPUT_EMBEDDINGS`.
"""

from collections.abc import Callable
from enum import StrEnum
from functools import partial
from typing import Literal

import torch
import torch.nn.functional as F
from torch import nn

SMALL_EMBEDDING_DIM = 64
"""Width of the small learned table of `static_small` and `small_only`, as in the preliminary experiment."""


class InputEmbedding(StrEnum):
    """Names of the registered input embeddings."""

    LEARNED = 'learned'
    STATIC = 'static'
    STATIC_SMALL = 'static_small'
    STATIC_UNIT = 'static_unit'
    STATIC_INIT = 'static_init'
    SMALL_ONLY = 'small_only'


class LearnedInput(nn.Module):
    """A learned table with one row per token: the ordinary language model input."""

    def __init__(self, vocab_size: int, embedding_size: int, hidden_size: int) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, hidden_size)

    def forward(self, input_ids: torch.Tensor, static_table: torch.Tensor) -> torch.Tensor:
        """Look up each token.

        Args:
            input_ids: `(B, T)` token ids.
            static_table: `(V, D)` static table. Unused.

        Returns:
            `(B, T, H)` inputs.
        """
        return self.embedding(input_ids)


class ProjectedInput(nn.Module):
    """Static rows, a small learned table, or both, projected to the model width.

    The static rows stay fixed: they are read from the model's frozen table. With `trainable_rows` the module
    reads its own copy of the table instead, which starts equal to it and is trained.

    Args:
        vocab_size: Rows of the static table.
        embedding_size: Width of the static table.
        hidden_size: Model width.
        rows: `scaled` uses the static rows as stored (median row norm 1), `unit` scales each row to length 1,
            `None` uses no static rows.
        small: Also read a learned table of width `SMALL_EMBEDDING_DIM`.
        trainable_rows: Read a trained copy of the static rows. `copy_static_rows` fills it.
    """

    def __init__(
        self,
        vocab_size: int,
        embedding_size: int,
        hidden_size: int,
        rows: Literal['scaled', 'unit'] | None,
        small: bool,
        trainable_rows: bool = False,
    ) -> None:
        super().__init__()
        self.rows = rows
        self.rows_table = nn.Parameter(torch.zeros(vocab_size, embedding_size)) if trainable_rows else None
        self.small = nn.Embedding(vocab_size, SMALL_EMBEDDING_DIM) if small else None
        width = (embedding_size if rows is not None else 0) + (SMALL_EMBEDDING_DIM if small else 0)
        self.proj = nn.Linear(width, hidden_size)

    def copy_static_rows(self, static_table: torch.Tensor) -> None:
        """Start the trained copy of the rows, if this module has one, from `static_table`."""
        if self.rows_table is not None:
            with torch.no_grad():
                self.rows_table.copy_(static_table)

    def forward(self, input_ids: torch.Tensor, static_table: torch.Tensor) -> torch.Tensor:
        """Concatenate the chosen parts and project them.

        Args:
            input_ids: `(B, T)` token ids.
            static_table: `(V, D)` static table.

        Returns:
            `(B, T, H)` inputs.
        """
        parts = []
        if self.rows is not None:
            rows = (static_table if self.rows_table is None else self.rows_table)[input_ids]
            parts.append(F.normalize(rows, dim=-1) if self.rows == 'unit' else rows)
        if self.small is not None:
            parts.append(self.small(input_ids))
        return self.proj(torch.cat(parts, dim=-1))


INPUT_EMBEDDINGS: dict[InputEmbedding, Callable[[int, int, int], nn.Module]] = {
    InputEmbedding.LEARNED: LearnedInput,
    InputEmbedding.STATIC: partial(ProjectedInput, rows='scaled', small=False),
    InputEmbedding.STATIC_SMALL: partial(ProjectedInput, rows='scaled', small=True),
    InputEmbedding.STATIC_UNIT: partial(ProjectedInput, rows='unit', small=False),
    InputEmbedding.STATIC_INIT: partial(ProjectedInput, rows='scaled', small=False, trainable_rows=True),
    InputEmbedding.SMALL_ONLY: partial(ProjectedInput, rows=None, small=True),
}
