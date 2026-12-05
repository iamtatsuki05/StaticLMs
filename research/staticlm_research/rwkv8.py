"""The inputs of RWKV-8's two published mechanisms for the RWKV-7 body (`p1-arch-exploration-5.md`); the body's
side, DeepEmbed, is `mixer_body.DeepEmbed`.

ROSA (BlinkDL, "RWKV-8 ROSA: Beyond Attention", 2025-10-11, RWKV-LM `RWKV-8-ROSA.png`): for each position i, the token
that followed the most recent earlier occurrence of the longest suffix of x_0..x_i that occurred before,

    y_i = x_{j+1} for the j < i that maximises m with x_{j-m..j} = x_{i-m..i} (m >= 0; ties: the largest j), else -1,

and the model adds Emb(ROSA(x)) to its input ("especially early" tensors). The published Emb is a learned table;
`static_rosa` reads the frozen static row of the predicted token through a learned map instead, so the input stays
the frozen table and learned maps.

| name | what it reads |
|---|---|
| `static_rosa` | `static`'s projected row, plus a learned map of the frozen row of ROSA's token (0 where none) |
| `static_rosa_learned` | the same with a learned row per ROSA token, the published Emb(ROSA(x)) |
| `static_ids` | `static`'s projected row, with the token ids beside it for `deep_embed='learned'` (`encode_ids`) |

The ROSA inputs need the tokens before a position, so a one-token decode step is refused (as `NgramInput` does).
"""

import torch
from torch import nn

from staticlm.models.static_lm.modeling_static_lm import ProjectedInput
from staticlm_research.mixer_body import ID_BASE, encode_ids


def rosa_reference(x: list[int]) -> list[int]:
    """ROSA by the published suffix automaton (`RWKV-8-ROSA.png`, the function `ROSA`), names spelled out: O(n)
    space, typically O(n) time. The reference `rosa` is checked against; also the form a decode step would run."""
    n = len(x)
    out = [-1] * n
    size = 2 * n + 1
    edges: list[dict[int, int] | None] = [None] * size  # transitions of each state
    link = [-1] * size  # suffix link
    length = [0] * size  # longest string of the state
    last_end = [-1] * size  # end position of the state's latest occurrence before the current position
    edges[0] = {}
    last, free = 0, 1
    for i, token in enumerate(x):
        state = free
        free += 1
        edges[state] = {}
        length[state] = length[last] + 1
        p = last
        while p != -1 and token not in edges[p]:  # type: ignore[operator]
            edges[p][token] = state  # type: ignore[index]
            p = link[p]
        if p == -1:
            link[state] = 0
        else:
            q = edges[p][token]  # type: ignore[index]
            if length[p] + 1 == length[q]:
                link[state] = q
            else:
                clone = free
                free += 1
                edges[clone] = edges[q].copy()  # type: ignore[union-attr]
                length[clone] = length[p] + 1
                link[clone] = link[q]
                last_end[clone] = last_end[q]
                while p != -1 and edges[p][token] == q:  # type: ignore[index]
                    edges[p][token] = clone  # type: ignore[index]
                    p = link[p]
                link[q] = link[state] = clone
        v = last = state
        while v != -1:
            if length[v] > 0 and last_end[v] >= 0:
                out[i] = x[last_end[v] + 1]
                break
            v = link[v]
        v = last
        while v != -1 and last_end[v] < i:
            last_end[v] = i
            v = link[v]
    return out


@torch.compiler.disable
@torch.no_grad()
def rosa(input_ids: torch.Tensor, rows_per_pass: int = 8) -> torch.Tensor:
    """ROSA of each row of `(B, T)` token ids, `(B, T)`, -1 where nothing matches: `rosa_reference` in tensor form.

    For each lag d = i - j, the length of the common suffix of x_0..x_i and x_0..x_j is the run of equal pairs
    x_{i-k} = x_{j-k} that ends at i along that diagonal; the answer is the lag of the longest run, the smallest lag
    on a tie (the largest j). O(T^2) work per row, in `rows_per_pass` rows at a time to bound the memory
    (several tensors of `rows_per_pass` x T^2 x 4 or 8 bytes: about 1 GB at its peak for 8 rows of 2,048).
    """
    length = input_ids.shape[1]
    if length < 2:
        return torch.full_like(input_ids, -1)
    position = torch.arange(length, device=input_ids.device)
    lag = position[1:, None]  # (T-1, 1): lags 1..T-1
    earlier = position[None, :] - lag  # (T-1, T): j = i - d
    valid = earlier >= 0
    outputs = []
    for rows in input_ids.split(rows_per_pass):
        x = rows.to(torch.int32)
        same = (x[:, None, :] == x[:, earlier.clamp(min=0)]) & valid  # (R, T-1, T)
        # Run length ending at i: i minus the last position at or before i where the pair differs.
        breaks = torch.where(same, -1, position.to(torch.int32)).cummax(dim=-1).values
        run = torch.where(same, position.to(torch.int32) - breaks, 0)
        score = run * length - lag.to(torch.int32)  # longest run first, then smallest lag
        best = score.max(dim=1)  # scores differ at every lag: no ties
        found = best.values > 0
        # The lag of row k is k + 1, so the token after j = i - lag sits at i - k.
        next_position = (position - best.indices).clamp(min=0)
        outputs.append(torch.where(found, x.gather(1, next_position), -1).long())
    return torch.cat(outputs) if outputs else torch.full_like(input_ids, -1)


class RosaInput(ProjectedInput):
    """`static` plus Emb(ROSA(x)): the projected frozen row of each token, plus a vector of the token ROSA predicts
    there (zero where it predicts none). `learned`: a learned row per predicted token, the published form
    (`vocab_size` x `hidden_size` trained parameters). Otherwise the frozen row of the predicted token through a
    learned map, no bias (`embedding_size` x `hidden_size`)."""

    def __init__(self, vocab_size: int, embedding_size: int, hidden_size: int, learned: bool) -> None:
        super().__init__(vocab_size, embedding_size, hidden_size, rows='scaled', small=False)
        self.rosa_rows = nn.Embedding(vocab_size, hidden_size) if learned else None
        self.rosa_proj = None if learned else nn.Linear(embedding_size, hidden_size, bias=False)

    def forward(self, input_ids: torch.Tensor, static_table: torch.Tensor | None) -> torch.Tensor:
        """`(B, T, H)` inputs of the `(B, T)` token ids.

        Raises:
            ValueError: One token, as a decode step with a cache passes it: ROSA needs the tokens before it.
        """
        if input_ids.shape[1] == 1:
            raise ValueError('the ROSA input needs the tokens before a position; score whole sequences')
        assert static_table is not None
        predicted = rosa(input_ids)
        found = (predicted >= 0)[..., None]
        token = predicted.clamp(min=0)
        if self.rosa_rows is not None:
            extra = self.rosa_rows(token)
        else:
            assert self.rosa_proj is not None
            extra = self.rosa_proj(static_table[token].to(self.rosa_proj.weight.dtype))
        x = super().forward(input_ids, static_table)
        return x + (extra * found).to(x.dtype)


class IdsInput(ProjectedInput):
    """`static`, with each token's id in two more columns (`encode_ids`) for a body with `deep_embed='learned'`."""

    def __init__(self, vocab_size: int, embedding_size: int, hidden_size: int) -> None:
        if vocab_size > 256 * ID_BASE:
            raise ValueError(f'the ids of a vocabulary of {vocab_size} do not fit two bfloat16 columns')
        super().__init__(vocab_size, embedding_size, hidden_size, rows='scaled', small=False)

    def forward(self, input_ids: torch.Tensor, static_table: torch.Tensor | None) -> torch.Tensor:
        x = super().forward(input_ids, static_table)
        return torch.cat([x, encode_ids(input_ids, x.dtype)], dim=-1)
