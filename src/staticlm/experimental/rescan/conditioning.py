"""How the sentence vector enters the decoder.

Every module maps a sentence vector `(B, D)` and the static rows of the target tokens `(B, T, D)`
to one conditioning vector per position `(B, T, H)`. Position `t` may only use target rows before
`t`; the decoder relies on this to stay causal.
"""

from enum import StrEnum

import torch
from torch import nn


class Conditioning(StrEnum):
    """Names of the registered conditioning modules."""

    RAW = 'raw'
    SHOW_ROWS = 'show_rows'
    RESIDUAL = 'residual'


class RawConditioning(nn.Module):
    """Gives every position the same projected sentence vector."""

    def __init__(self, embedding_size: int, hidden_size: int) -> None:
        super().__init__()
        self.sentence_proj = nn.Linear(embedding_size, hidden_size, bias=False)

    def forward(self, sentence_embedding: torch.Tensor, target_rows: torch.Tensor) -> torch.Tensor:
        """Project the sentence vector and repeat it over positions.

        Args:
            sentence_embedding: `(B, D)` sentence vectors.
            target_rows: `(B, T, D)` static rows of the target tokens. Only `T` is used.

        Returns:
            `(B, T, H)` conditioning vectors.
        """
        projected = self.sentence_proj(sentence_embedding)
        return projected[:, None].expand(-1, target_rows.shape[1], -1)


class ShowRowsConditioning(RawConditioning):
    """Raw conditioning plus the projected static row of the previous token.

    The decoder sees which rows have already been emitted but has to do the subtraction itself.
    This is the control for `residual`.
    """

    def __init__(self, embedding_size: int, hidden_size: int) -> None:
        super().__init__(embedding_size, hidden_size)
        self.row_proj = nn.Linear(embedding_size, hidden_size, bias=False)

    def forward(self, sentence_embedding: torch.Tensor, target_rows: torch.Tensor) -> torch.Tensor:
        """Add the previous token's projected row to the raw conditioning.

        Args:
            sentence_embedding: `(B, D)` sentence vectors.
            target_rows: `(B, T, D)` static rows of the target tokens.

        Returns:
            `(B, T, H)` conditioning vectors. Position 0 sees a zero row.
        """
        previous_rows = torch.cat([torch.zeros_like(target_rows[:, :1]), target_rows[:, :-1]], dim=1)
        return super().forward(sentence_embedding, target_rows) + self.row_proj(previous_rows)


class ResidualConditioning(nn.Module):
    """Gives position `t` the part of the sentence vector not yet explained by tokens before `t`."""

    def __init__(self, embedding_size: int, hidden_size: int) -> None:
        super().__init__()
        self.sentence_proj = nn.Linear(embedding_size, hidden_size, bias=False)

    def forward(self, sentence_embedding: torch.Tensor, target_rows: torch.Tensor) -> torch.Tensor:
        """Project `sentence_embedding - sum(target_rows[:, :t])` for every position `t`.

        Args:
            sentence_embedding: `(B, D)` sentence vectors.
            target_rows: `(B, T, D)` static rows of the target tokens.

        Returns:
            `(B, T, H)` conditioning vectors.
        """
        emitted = target_rows.cumsum(dim=1) - target_rows
        return self.sentence_proj(sentence_embedding[:, None] - emitted)


CONDITIONINGS: dict[Conditioning, type[nn.Module]] = {
    Conditioning.RAW: RawConditioning,
    Conditioning.SHOW_ROWS: ShowRowsConditioning,
    Conditioning.RESIDUAL: ResidualConditioning,
}


def build_conditioning(name: str, embedding_size: int, hidden_size: int) -> nn.Module:
    """Instantiate a registered conditioning module.

    Args:
        name: A `Conditioning` value.
        embedding_size: Width `D` of the static table.
        hidden_size: Width `H` of the decoder.

    Returns:
        The conditioning module.
    """
    return CONDITIONINGS[Conditioning(name)](embedding_size, hidden_size)
