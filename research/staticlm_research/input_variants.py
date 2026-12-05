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

And the N-gram inputs of the round-3 pilot B (`p1-arch-exploration-3.md`), `NgramInput`:

| name | what it reads |
|---|---|
| `static_small_ngram` | `static_small`'s rows and rows of hashed bigrams and trigrams, the N-gram tables trained |
| `static_small_ngram_frozen` | the same, the N-gram tables frozen at their random initialisation |

The subsets are the token ids of `input_subsets.json`, written by `research/tools/input_subsets.py` for
potion-base-8M and FineWeb `sample/10BT/000_00000.parquet`.

The RWKV-8 inputs `static_rosa`, `static_rosa_learned` and `static_ids` are described in `staticlm_research.rwkv8`.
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
from staticlm_research.rwkv8 import IdsInput, RosaInput
from staticlm_research.scaling import NGRAM_ROWS, NGRAM_WIDTH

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


NGRAM_SEED = 0


def ngram_ids(input_ids: torch.Tensor, vocab_size: int, history: torch.Tensor | None = None) -> torch.Tensor:
    """The row of each position's bigram and trigram in `NgramInput`'s two tables, stacked as one `(2 R, W)` table.

    With `P = vocab_size + 1` symbols (the token ids and `vocab_size` for "no token"), the N-gram ending at a position
    with tokens `a, b, c` (`c` the position's own) is hashed as `(b P + c) mod R` (bigram) and
    `R + ((a P + b) P + c) mod R` (trigram), in int64 (the largest value, about 2.6e13, fits), so that any language
    reproduces it. A position whose predecessors lie before the sequence reads `vocab_size` for them: the first
    position of a block of training or scoring, and the first position of a decode, unless `history` gives them.

    Args:
        input_ids: `(B, T)` token ids.
        vocab_size: Tokens of the vocabulary.
        history: `(B, 2)` the two tokens before `input_ids` (`vocab_size` where there is none), for a decode step.

    Returns:
        `(B, T, 2)` int64 rows.
    """
    if history is None:
        history = input_ids.new_full((input_ids.shape[0], 2), vocab_size)
    window = torch.cat([history, input_ids], dim=1).long()
    symbols = vocab_size + 1
    a, b, c = window[:, :-2], window[:, 1:-1], window[:, 2:]
    bigram = (b * symbols + c) % NGRAM_ROWS
    trigram = ((a * symbols + b) * symbols + c) % NGRAM_ROWS + NGRAM_ROWS
    return torch.stack([bigram, trigram], dim=-1)


class NgramInput(nn.Module):
    """`static_small` with the rows of the bigram and the trigram that end at each position appended:
    `proj([static row ; learned row ; bigram row ; trigram row])`, the projection 384 wide instead of 320.

    The two N-gram tables (`NGRAM_ROWS` x `NGRAM_WIDTH` each, rows from `ngram_ids`) start as N(0, 1/W) from the
    seed `NGRAM_SEED`, so that a row has a length of about 1, as the static rows have (median 1). Trained, they are the
    parameter `ngram`. Frozen, they are the buffer `ngram_static_table`, saved with the weights like the static table
    (from_pretrained builds the model on the meta device and fills only what the checkpoint holds, so a table rebuilt
    from the seed would not survive loading), never trained and not counted among the parameters.

    Args:
        vocab_size: Rows of the static table.
        embedding_size: Width of the static table.
        hidden_size: Model width.
        trained: Train the N-gram tables.
    """

    def __init__(self, vocab_size: int, embedding_size: int, hidden_size: int, trained: bool) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        generator = torch.Generator().manual_seed(NGRAM_SEED)
        rows = torch.randn(2 * NGRAM_ROWS, NGRAM_WIDTH, generator=generator) / NGRAM_WIDTH**0.5
        self.ngram: nn.Parameter | None = nn.Parameter(rows) if trained else None
        self.ngram_static_table: torch.Tensor | None
        self.register_buffer('ngram_static_table', None if trained else rows)
        self.small = nn.Embedding(vocab_size, SMALL_EMBEDDING_DIM)
        self.proj = nn.Linear(embedding_size + SMALL_EMBEDDING_DIM + 2 * NGRAM_WIDTH, hidden_size)

    def forward(
        self, input_ids: torch.Tensor, static_table: torch.Tensor | None, history: torch.Tensor | None = None
    ) -> torch.Tensor:
        """`(B, T, H)` inputs of the `(B, T)` token ids; `history` as `ngram_ids` takes it.

        Raises:
            ValueError: One token without `history`: a decode step with a cache (`generate`), which staticlm calls
                without the tokens before it, so that its N-gram rows would be those of a block's first position.
                Whole blocks are scored as they are; a decode step reads its history through
                `research/tools/arch3_step_onnx.py`'s `WindowBackend`. Packed rows (`document_ids`) are not
                separated: a document's first positions hash the tokens of the one before it.
        """
        if history is None and input_ids.shape[1] == 1:
            raise ValueError(
                'the N-gram input needs the two tokens before a one-token step, which a decode with a cache does not '
                'pass; score whole sequences, or decode through the ONNX step of research/tools/arch3_step_onnx.py'
            )
        assert static_table is not None
        table = self.ngram if self.ngram is not None else self.ngram_static_table
        assert table is not None
        dtype = self.proj.weight.dtype
        ngrams = F.embedding(ngram_ids(input_ids, self.vocab_size, history), table).flatten(-2)
        # DeepSpeed's bf16 and fp16 cast the parameters and leave the frozen tables, buffers, in float32.
        parts = [static_table[input_ids].to(dtype), self.small(input_ids), ngrams.to(dtype)]
        return self.proj(torch.cat(parts, dim=-1))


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
    'static_small_ngram': InputSpec(TableUse.READ, partial(NgramInput, trained=True)),
    'static_small_ngram_frozen': InputSpec(TableUse.READ, partial(NgramInput, trained=False)),
    'static_rosa': InputSpec(TableUse.READ, partial(RosaInput, learned=False)),
    'static_rosa_learned': InputSpec(TableUse.READ, partial(RosaInput, learned=True)),
    'static_ids': InputSpec(TableUse.READ, IdsInput),
}
"""The input variants, by the name `config.input_embedding` gives."""


def register() -> None:
    """Add `INPUT_VARIANTS` to staticlm's `INPUT_EMBEDDINGS`. Not done on import: staticlm's tests build every mode of
    the registry at their own small vocabulary, which the subsets do not fit."""
    INPUT_EMBEDDINGS.update(INPUT_VARIANTS)
