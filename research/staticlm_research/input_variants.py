"""Variants of the `static_small` input that change its learned part: the width of the learned rows, and which tokens
have one. `register()` adds them to staticlm's `INPUT_EMBEDDINGS`; the entry points `staticlm_research.train`,
`.evaluate` and `.downstream` and `research/tools/check_blimp_by_hand.py` call it, and other code that loads such a
model calls it first.

| name | learned rows | width |
|---|---|---|
| `static_small16`, `static_small32`, `static_small128` | every token | 16, 32, 128 |
| `static_small_row_lt_0.5`, `static_small_row_lt_0.9` | tokens whose static row is shorter than 0.5 / 0.9 | 64 |
| `static_small_top_1000` | the 1,000 most frequent tokens of the training file | 64 |
| `static_small_row_ge_0.5` | every token except those of `row_lt_0.5` | 64 |

And the inputs of the scaling paper's controls and ablations, built from staticlm's `ProjectedInput`:

| name | what it reads |
|---|---|
| `static_small_trained` | `static_small` with the static rows trained, a copy of the table made when the model is built |
| `small_only_norm` | `small_only` (the learned 64-d rows and the projection), then `InputNorm` |
| `static_norm` | `static` (the frozen rows and the projection), then `InputNorm` |

The subsets are the token ids of `input_subsets.json`, written by `research/tools/input_subsets.py` for
potion-base-8M and FineWeb `sample/10BT/000_00000.parquet`.
"""

import json
from collections.abc import Sequence
from functools import cache, partial
from pathlib import Path
from typing import Any, Literal

import torch
import torch.nn.functional as F
from torch import nn

from staticlm.models.static_lm.modeling_static_lm import (
    INPUT_EMBEDDINGS,
    SMALL_EMBEDDING_DIM,
    InputSpec,
    ProjectedInput,
    TableUse,
)

SUBSETS_FILE = Path(__file__).with_name('input_subsets.json')
WIDTHS = (16, 32, 128)


class PartlyLearnedInput(nn.Module):
    """`static_small` with learned rows of any width, for every token or for some: `proj([static row ; learned row])`.

    A token without a learned row reads zeros in those dimensions. Only the rows of `token_ids` are stored, so the
    trainable parameters are those of the subset. `slot` maps each token id to its row of `small` (-1 for none); it is
    a buffer saved with the weights, so a saved model carries its subset.

    Args:
        vocab_size: Rows of the static table.
        embedding_size: Width of the static table.
        hidden_size: Model width.
        width: Width of the learned rows.
        token_ids: The tokens that have a learned row; `None` for every token.
    """

    def __init__(
        self, vocab_size: int, embedding_size: int, hidden_size: int, width: int, token_ids: Sequence[int] | None
    ) -> None:
        super().__init__()
        self.small = nn.Embedding(vocab_size if token_ids is None else len(token_ids), width)
        slot = None
        if token_ids is not None:
            slot = torch.full((vocab_size,), -1)
            slot[torch.tensor(token_ids)] = torch.arange(len(token_ids))
        self.slot: torch.Tensor | None
        self.register_buffer('slot', slot)
        self.proj = nn.Linear(embedding_size + width, hidden_size)

    def forward(self, input_ids: torch.Tensor, static_table: torch.Tensor | None) -> torch.Tensor:
        """Concatenate the static row and the learned row of each token and project them.

        Args:
            input_ids: `(B, T)` token ids.
            static_table: `(V, D)` static table.

        Returns:
            `(B, T, H)` inputs.
        """
        assert static_table is not None
        # DeepSpeed's bf16 and fp16 cast the parameters and leave the frozen table, a buffer, in float32.
        rows = static_table[input_ids].to(self.proj.weight.dtype)
        if self.slot is None:
            learned = self.small(input_ids)
        else:
            slot = self.slot[input_ids]
            # A product rather than indexing by a mask, whose shape would change with every batch under torch.compile.
            learned = self.small(slot.clamp(min=0)) * (slot >= 0).unsqueeze(-1).to(rows.dtype)
        return self.proj(torch.cat([rows, learned], dim=-1))


INPUT_NORM_GAIN = 0.02
"""The starting gain of `InputNorm`: the standard deviation of a learned input table's rows at initialization."""


class InputNorm(nn.Module):
    """A LayerNorm over the model width whose gain starts at `INPUT_NORM_GAIN`, so the normalized inputs start at the
    scale of a learned table's rows rather than 1. Its name keeps it out of transformers' initialization of norms (which
    would set the gain to 1) and, through the attribute name `norm`, out of weight decay."""

    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.full((hidden_size,), INPUT_NORM_GAIN))
        self.bias = nn.Parameter(torch.zeros(hidden_size))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.layer_norm(x, self.weight.shape, self.weight, self.bias)


class NormedInput(ProjectedInput):
    """`ProjectedInput` followed by `InputNorm`: the norm after the projection that keeps an input without a fixed
    scale (the learned rows alone, or the frozen rows alone) from diverging under AdamW at the grid's rates."""

    def __init__(
        self, vocab_size: int, embedding_size: int, hidden_size: int, rows: Literal['scaled'] | None, small: bool
    ) -> None:
        super().__init__(vocab_size, embedding_size, hidden_size, rows=rows, small=small)
        self.norm = InputNorm(hidden_size)

    def forward(self, input_ids: torch.Tensor, static_table: torch.Tensor | None) -> torch.Tensor:
        """`(B, T, H)` normalized inputs of the `(B, T)` token ids."""
        return self.norm(super().forward(input_ids, static_table))


@cache
def _subsets() -> dict[str, Any]:
    """`input_subsets.json`: `vocab_size` and `static_model`, the vocabulary its token ids belong to, and `subsets`."""
    record: dict[str, Any] = json.loads(SUBSETS_FILE.read_text())
    return record


def _subset_input(
    vocab_size: int, embedding_size: int, hidden_size: int, subset: str, complement: bool = False
) -> PartlyLearnedInput:
    """A `PartlyLearnedInput` of width 64 whose learned rows are those of `subset` in `input_subsets.json`, or, with
    `complement`, those of every other token."""
    record = _subsets()
    # Another vocabulary of any size would give these ids to other tokens without an error.
    if record['vocab_size'] != vocab_size:
        raise ValueError(
            f'the subsets are token ids of {record["static_model"]} ({record["vocab_size"]} tokens), not of a '
            f'vocabulary of {vocab_size}'
        )
    token_ids: list[int] = record['subsets'][subset]
    if complement:
        token_ids = sorted(set(range(vocab_size)) - set(token_ids))
    return PartlyLearnedInput(vocab_size, embedding_size, hidden_size, SMALL_EMBEDDING_DIM, token_ids)


INPUT_VARIANTS: dict[str, InputSpec] = {
    **{
        f'static_small{width}': InputSpec(TableUse.READ, partial(PartlyLearnedInput, width=width, token_ids=None))
        for width in WIDTHS
    },
    **{
        f'static_small_{subset}': InputSpec(TableUse.READ, partial(_subset_input, subset=subset))
        for subset in ('row_lt_0.5', 'row_lt_0.9', 'top_1000')
    },
    'static_small_row_ge_0.5': InputSpec(TableUse.READ, partial(_subset_input, subset='row_lt_0.5', complement=True)),
    'static_small_trained': InputSpec(
        TableUse.INIT, partial(ProjectedInput, rows='scaled', small=True, trainable_rows=True)
    ),
    'small_only_norm': InputSpec(TableUse.NONE, partial(NormedInput, rows=None, small=True)),
    'static_norm': InputSpec(TableUse.READ, partial(NormedInput, rows='scaled', small=False)),
}
"""The input variants, by the name `config.input_embedding` gives."""


def register() -> None:
    """Add `INPUT_VARIANTS` to staticlm's `INPUT_EMBEDDINGS`. Not done on import: staticlm's tests build every mode of
    the registry at their own small vocabulary, which the subsets do not fit."""
    INPUT_EMBEDDINGS.update(INPUT_VARIANTS)
