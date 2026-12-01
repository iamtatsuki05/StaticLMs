"""How a causal language model turns the tokens it reads into per-position inputs.

Every module maps the tokens read at each position `(B, T)` (the targets shifted right, with the BOS id
`vocab_size` at position 0) and the static table `(V, D)` to one input vector per position `(B, T, H)`.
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
    """A learned table with one row per token and one for BOS: the ordinary language model input."""

    def __init__(self, vocab_size: int, embedding_size: int, hidden_size: int) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size + 1, hidden_size)

    def forward(self, input_ids: torch.Tensor, static_table: torch.Tensor) -> torch.Tensor:
        """Look up each token.

        Args:
            input_ids: `(B, T)` tokens read, BOS included.
            static_table: `(V, D)` static table. Unused.

        Returns:
            `(B, T, H)` inputs.
        """
        return self.embedding(input_ids)


class ProjectedInput(nn.Module):
    """Static rows, a small learned table, or both, projected to the model width.

    The static rows stay fixed: they are read from the model's frozen table. With `trainable_rows` the module
    reads its own copy of the table instead, which starts equal to it and is trained. BOS has a zero static row,
    and a learned vector `bos` is added at position 0.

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
        self.bos_token_id = vocab_size
        self.small = nn.Embedding(vocab_size + 1, SMALL_EMBEDDING_DIM) if small else None
        width = (embedding_size if rows is not None else 0) + (SMALL_EMBEDDING_DIM if small else 0)
        self.proj = nn.Linear(width, hidden_size)
        self.bos = nn.Parameter(torch.zeros(hidden_size))

    def copy_static_rows(self, static_table: torch.Tensor) -> None:
        """Start the trained copy of the rows, if this module has one, from `static_table`."""
        if self.rows_table is not None:
            with torch.no_grad():
                self.rows_table.copy_(static_table)

    def forward(self, input_ids: torch.Tensor, static_table: torch.Tensor) -> torch.Tensor:
        """Concatenate the chosen parts, project them, and add `bos` at position 0.

        Args:
            input_ids: `(B, T)` tokens read, BOS included.
            static_table: `(V, D)` static table.

        Returns:
            `(B, T, H)` inputs.
        """
        parts = []
        if self.rows is not None:
            is_bos = input_ids == self.bos_token_id
            table = static_table if self.rows_table is None else self.rows_table
            rows = table[input_ids.masked_fill(is_bos, 0)].masked_fill(is_bos[..., None], 0.0)
            parts.append(F.normalize(rows, dim=-1) if self.rows == 'unit' else rows)
        if self.small is not None:
            parts.append(self.small(input_ids))
        hidden = self.proj(torch.cat(parts, dim=-1))
        return torch.cat([hidden[:, :1] + self.bos, hidden[:, 1:]], dim=1)


INPUT_EMBEDDINGS: dict[InputEmbedding, Callable[[int, int, int], nn.Module]] = {
    InputEmbedding.LEARNED: LearnedInput,
    InputEmbedding.STATIC: partial(ProjectedInput, rows='scaled', small=False),
    InputEmbedding.STATIC_SMALL: partial(ProjectedInput, rows='scaled', small=True),
    InputEmbedding.STATIC_UNIT: partial(ProjectedInput, rows='unit', small=False),
    InputEmbedding.STATIC_INIT: partial(ProjectedInput, rows='scaled', small=False, trainable_rows=True),
    InputEmbedding.SMALL_ONLY: partial(ProjectedInput, rows=None, small=True),
}


def build_input_embedding(name: str, vocab_size: int, embedding_size: int, hidden_size: int) -> nn.Module:
    """Instantiate a registered input embedding.

    Args:
        name: An `InputEmbedding` value.
        vocab_size: Rows of the static table.
        embedding_size: Width of the static table.
        hidden_size: Model width.

    Returns:
        The input module.
    """
    return INPUT_EMBEDDINGS[InputEmbedding(name)](vocab_size, embedding_size, hidden_size)
