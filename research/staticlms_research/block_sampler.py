"""Sampling for P3 (design sections 4.3 and 8, step 4): an exact float64 inverse-CDF sampler, the block-diffusion
decoder with its commit rule, and the autoregressive loop with the same sampler, on PyTorch or on the ONNX graph of
`export_onnx_model(..., scores='chosen')`.

Block decoding. Blocks of `block_size` positions in order, from position 0, as in training; the prompt's positions
are known tokens, every other position of a block starts as the mask token. Each call scores the masked positions of
the current block given the committed blocks before it, samples a token at each from the softmax over every token but
the mask token (MDLM's SUBS parameterisation) at `temperature` (nucleus `top_p`), and commits some of them
(`Commit`); the block is done when no position is masked.
Committed blocks attend among themselves both ways, as the clean copy did in training. On ONNX the first call of a
block also writes the blocks finished since the last write into the cache (the fused call of the design), and the
other calls keep nothing.

The random numbers: every call draws one uniform per position of the block and row from the caller's
`numpy.random.Generator`, whether the position is masked or not, so PyTorch and ONNX consume the same stream and give
the same tokens unless a score difference of about 1e-6 moves a draw across a boundary.
"""

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal, Protocol

import numpy as np
import torch

from staticlms.backend.onnx import OnnxBackend
from staticlms.models.static_lm.modeling_static_lm import StaticLMForCausalLM

CHUNK = 256
"""Columns per chunk of `sample_rows`: the cumulative sum runs over the chunk sums, then inside one chunk."""


def sample_rows(
    logits: np.ndarray, uniforms: np.ndarray, temperature: float = 1.0, top_p: float = 1.0
) -> tuple[np.ndarray, np.ndarray]:
    """Draw one token per row by the inverse CDF in float64, and its probability.

    Exact: the token is the first whose cumulative probability exceeds `u` times the total, with the probabilities
    `exp((logit - max) / temperature)` in float64. The cumulative sum runs over chunk sums and then within the chosen
    chunk, which gives the token a full cumulative sum gives except where rounding of the order 1e-16 of the total
    moves a boundary. `top_p` below 1 keeps the smallest set of most probable tokens whose probability reaches it.

    Args:
        logits: `(R, V)` scores.
        uniforms: `(R,)` draws in [0, 1).
        temperature: Divides the scores.
        top_p: Nucleus mass.

    Returns:
        `(R,)` int64 tokens and `(R,)` float64 probabilities of them under the distribution sampled from.
    """
    return draw_rows(nucleus_weights(logits, temperature, top_p), uniforms)


def nucleus_weights(logits: np.ndarray, temperature: float = 1.0, top_p: float = 1.0) -> np.ndarray:
    """`(R, V)` float64 weights of the distribution `sample_rows` samples: `exp((logit - max) / temperature)`, 0
    outside the nucleus. The most probable token's weight is 1."""
    if not (math.isfinite(temperature) and temperature > 0):
        raise ValueError(f'temperature must be positive, got {temperature}')
    if not (math.isfinite(top_p) and 0 < top_p <= 1.0):
        raise ValueError(f'top_p must be in (0, 1], got {top_p}')
    scores = logits.astype(np.float64) / temperature
    weights = np.exp(scores - scores.max(axis=1, keepdims=True))
    if top_p < 1:
        order = np.argsort(-weights, axis=1)
        sorted_weights = np.take_along_axis(weights, order, axis=1)
        cumulative = np.cumsum(sorted_weights, axis=1)
        total = cumulative[:, -1:]
        # Keep a token if the mass before it is below top_p: the smallest set reaching top_p.
        keep = (cumulative - sorted_weights) < top_p * total
        np.put_along_axis(weights, order, np.where(keep, sorted_weights, 0.0), axis=1)
    return weights


def draw_rows(weights: np.ndarray, uniforms: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """`sample_rows` from the `(R, V)` weights of `nucleus_weights`."""
    rows, vocab = weights.shape
    padded = np.pad(weights, ((0, 0), (0, -vocab % CHUNK)))
    chunks = padded.reshape(rows, -1, CHUNK)
    chunk_cumulative = np.cumsum(chunks.sum(axis=2), axis=1)
    total = chunk_cumulative[:, -1]
    target = uniforms * total
    chunk = np.minimum((chunk_cumulative <= target[:, None]).sum(axis=1), chunk_cumulative.shape[1] - 1)
    before = np.where(chunk > 0, np.take_along_axis(chunk_cumulative, (chunk - 1).clip(0)[:, None], 1)[:, 0], 0.0)
    inside = np.cumsum(chunks[np.arange(rows), chunk], axis=1) + before[:, None]
    offset = np.minimum((inside <= target[:, None]).sum(axis=1), CHUNK - 1)
    tokens = np.minimum(chunk * CHUNK + offset, vocab - 1)
    # A token of weight 0 (outside the nucleus, or past the end by rounding) is never returned: step back to the
    # last token with weight.
    chosen = weights[np.arange(rows), tokens]
    if (chosen == 0).any():
        for row in np.flatnonzero(chosen == 0):
            tokens[row] = np.flatnonzero(weights[row, : tokens[row] + 1])[-1]
        chosen = weights[np.arange(rows), tokens]
    return tokens.astype(np.int64), chosen / total


def max_probability(logits: np.ndarray, temperature: float = 1.0, top_p: float = 1.0) -> np.ndarray:
    """`(R,)` the largest probability of each row's distribution as `sample_rows` samples it, in float64."""
    return 1 / nucleus_weights(logits, temperature, top_p).sum(axis=1)


def reference_sample_rows(logits: np.ndarray, uniforms: np.ndarray) -> np.ndarray:
    """The plain float64 inverse CDF at temperature 1 (one cumulative sum over the vocabulary), for tests and the
    sampler benchmark."""
    scores = logits.astype(np.float64)
    weights = np.exp(scores - scores.max(axis=1, keepdims=True))
    cumulative = np.cumsum(weights, axis=1)
    targets = uniforms * cumulative[:, -1]
    return np.array([np.searchsorted(c, t, side='right') for c, t in zip(cumulative, targets, strict=True)])


@dataclass(frozen=True)
class Commit:
    """Which positions a call commits: those whose confidence is at least `tau`, and the most confident one in any
    case; or, with `calls`, a block in that many calls, the most confident ceil(masked / calls left) each time.
    Exactly one of the two.

    The confidence (`by`): `'sample'`, the probability of the token sampled at the position, every masked position
    sampled (the design's rule, section 4.3); `'max'`, the largest probability of the position's distribution, and
    only the committed positions are sampled (LLaDA's and EB-Sampler's rule, review item X3). Both compute every
    masked position's distribution once; `'max'` saves the inverse-CDF draws of the positions that stay masked,
    a small part of a call's sampling cost."""

    tau: float | None = None
    calls: int | None = None
    by: Literal['sample', 'max'] = 'sample'

    def __post_init__(self) -> None:
        if (self.tau is None) == (self.calls is None):
            raise ValueError('give tau or calls, not both or neither')
        if self.by not in ('sample', 'max'):
            raise ValueError(f"by must be 'sample' or 'max', not {self.by!r}")
        if self.calls is not None and self.calls < 1:
            raise ValueError(f'calls must be at least 1, got {self.calls}')

    def choose(self, probs: np.ndarray, call: int) -> np.ndarray:
        """Bool mask over the masked positions `probs` (their sampled tokens' probabilities) at the block's `call`-th
        call (from 0)."""
        if self.tau is not None:
            chosen = probs >= self.tau
        else:
            assert self.calls is not None
            left = max(1, self.calls - call)
            count = math.ceil(len(probs) / left)
            chosen = np.zeros(len(probs), dtype=bool)
            chosen[np.argsort(-probs, kind='stable')[:count]] = True
        chosen[np.argmax(probs)] = True
        return chosen


def block_allowed(start: int, end: int, block_size: int) -> np.ndarray:
    """`(end - start, end - start)` bool: position j may be attended from position i if its block is not later."""
    blocks = np.arange(start, end) // block_size
    return blocks[None, :] <= blocks[:, None]


class Denoiser(Protocol):
    def __call__(self, tokens: np.ndarray, start: int, end: int, wanted: np.ndarray) -> np.ndarray:
        """`(B, K, V)` scores at the positions `start + wanted` `(B, K)` of the block [start, end) of `tokens`, given
        `tokens[:, :start]` as committed blocks."""
        ...

    def reset(self) -> None:
        """Forget the last sequence (`block_generate` calls it first)."""
        ...


class TorchDenoiser:
    """Scores a block with a full forward over the committed blocks and the block, with no cache."""

    def __init__(self, model: StaticLMForCausalLM, block_size: int) -> None:
        self.model, self.block_size = model, block_size

    def reset(self) -> None:
        pass

    @torch.no_grad()
    def __call__(self, tokens: np.ndarray, start: int, end: int, wanted: np.ndarray) -> np.ndarray:
        device = self.model.device
        ids = torch.from_numpy(tokens[:, :end]).to(device)
        allowed = torch.from_numpy(block_allowed(0, end, self.block_size)).to(device)
        dtype = self.model.dtype
        mask = torch.zeros(allowed.shape, dtype=dtype, device=device).masked_fill_(~allowed, torch.finfo(dtype).min)
        positions = torch.arange(end, device=device)[None].expand(ids.shape[0], -1)
        logits = self.model(
            ids, attention_mask=mask[None, None].expand(ids.shape[0], 1, -1, -1), position_ids=positions
        )
        block = logits.logits[:, start:end].float().cpu().numpy()
        return np.take_along_axis(block, wanted[..., None], axis=1)


class OnnxDenoiser:
    """Scores a block on an `OnnxBackend` of a graph that scores chosen positions; the first call of a block also
    writes the blocks finished since the last write into the cache."""

    def __init__(self, backend: OnnxBackend, block_size: int) -> None:
        if not backend.scores_chosen:
            raise ValueError("block decoding needs a graph exported with export_onnx_model(..., scores='chosen')")
        self.backend, self.block_size = backend, block_size
        self.reset()

    def reset(self) -> None:
        self.backend.reset()
        self.cached = 0

    def __call__(self, tokens: np.ndarray, start: int, end: int, wanted: np.ndarray) -> np.ndarray:
        first = self.cached
        batch = tokens.shape[0]
        allowed = block_allowed(first, end, self.block_size)
        bias = np.broadcast_to(np.where(allowed, np.float32(0), np.float32(-np.inf)), (batch, *allowed.shape))
        positions = np.broadcast_to(np.arange(first, end), (batch, end - first))
        scores = self.backend.score(
            np.ascontiguousarray(tokens[:, first:end]),
            np.ascontiguousarray(positions),
            positions=wanted + (start - first),
            new_bias=np.ascontiguousarray(bias),
            commit=start - first,
        )
        self.cached = start
        return scores


def block_generate(
    denoiser: Denoiser,
    prompt: np.ndarray,
    new_tokens: int,
    block_size: int,
    mask_token_id: int,
    commit: Commit,
    rng: np.random.Generator,
    temperature: float = 1.0,
    top_p: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Continue `prompt` `(B, P)` by `new_tokens` tokens; return the `(B, P + new_tokens)` tokens and the `(B,)` calls
    each row needed (the calls in which it still had a masked position, as it would decode alone).

    The rows advance block by block together; a row whose block is done waits (and still draws its uniforms).
    """
    denoiser.reset()
    batch, length = prompt.shape
    total = length + new_tokens
    tokens = np.full((batch, total), mask_token_id, dtype=np.int64)
    tokens[:, :length] = prompt
    masked = np.zeros((batch, total), dtype=bool)
    masked[:, length:] = True
    calls = np.zeros(batch, dtype=np.int64)
    for start in range(0, total, block_size):
        end = min(start + block_size, total)
        call = 0
        while masked[:, start:end].any():
            open_ = masked[:, start:end]
            count = int(open_.sum(axis=1).max())
            # Each row's masked positions, padded with its first one so that the rows stack.
            wanted = np.stack([np.resize(np.flatnonzero(row) if row.any() else [0], count) for row in open_])
            scores = denoiser(tokens, start, end, wanted)
            scores[..., mask_token_id] = -np.inf
            calls += open_.any(axis=1)
            uniforms = rng.random((batch, end - start))
            for row in range(batch):
                where = np.flatnonzero(open_[row])
                if not len(where):
                    continue
                rows = scores[row, : len(where)]
                if commit.by == 'max':
                    weights = nucleus_weights(rows, temperature, top_p)
                    chosen = commit.choose(1 / weights.sum(axis=1), call)
                    drawn, _ = draw_rows(weights[chosen], uniforms[row, where[chosen]])
                else:
                    drawn, probs = sample_rows(rows, uniforms[row, where], temperature, top_p)
                    chosen = commit.choose(probs, call)
                    drawn = drawn[chosen]
                tokens[row, start + where[chosen]] = drawn
                masked[row, start + where[chosen]] = False
            call += 1
    return tokens, calls


def ar_generate(
    scores: Callable[[np.ndarray, np.ndarray], np.ndarray],
    prompt: np.ndarray,
    new_tokens: int,
    rng: np.random.Generator,
    temperature: float = 1.0,
    top_p: float = 1.0,
) -> np.ndarray:
    """Continue `prompt` with a next-token model whose `scores(input_ids, position_ids)` is a cached step that scores
    the token after the last (`OnnxBackend.logits`, `TorchBackend.logits`, reset by the caller), sampling by
    `sample_rows` with one uniform per row and token."""
    batch, length = prompt.shape
    tokens = np.empty((batch, length + new_tokens), dtype=np.int64)
    tokens[:, :length] = prompt
    step = prompt
    for t in range(length, length + new_tokens):
        positions = np.broadcast_to(np.arange(t - step.shape[1], t), step.shape)
        logits = scores(np.ascontiguousarray(step), np.ascontiguousarray(positions))
        tokens[:, t], _ = sample_rows(logits, rng.random((batch,)), temperature, top_p)
        step = tokens[:, t : t + 1]
    return tokens
