"""Lossless draft-and-verify decoding for P3 (design sections 1.3, 4.4 and 8, step 7), at batch 1.

Two ways to draft, one verification (`verify`, Leviathan et al. 2023, Algorithm 1):

- `draft_generate`: a small causal model drafts `gamma` tokens, the target scores all `gamma + 1` positions in one
  call. No training. On PyTorch (`TorchScorer`, a forward over the whole sequence, no cache) or on ONNX
  (`OnnxScorer`, an `OnnxBackend` of a graph exported with `scores='chosen'`).
- `SpecHeads` and `heads_generate`: Medusa-1 shape on a frozen trunk. Head i (i = 1..k) predicts token t + 1 + i from
  the trunk's hidden state at position t. PyTorch only; ONNX for the heads is out of scope.

The heads' exact shape: the state the library's `lm_head` reads (`last_hidden_state`) is already after the trunk's
final norm, so head i applies a residual SwiGLU MLP to that state, `h + down(silu(gate(h)) * up(h))` with width
`text_config.intermediate_size`, and scores the result with the trunk's own `lm_head` and output table. No second
norm. `down` starts at zero, so a new head begins as the trunk's own next-token head.

Verification, greedy: accept draft i while it is the argmax of the target at its position; the next token is the
argmax at the first position that failed (or after the last draft). Sampling: accept draft x with probability
min(1, p(x) / q(x)); on the first rejection sample from norm(max(0, p - q)); with every draft accepted, one more token
from p. Either way a round yields the accepted drafts and one token, and the output has the target's distribution.

ONNX cache: a call cannot know which drafts will be accepted, so it keeps only the tokens already confirmed
(`commit`), and the next call feeds the accepted drafts again as ordinary new positions of the same call. The cache
therefore always holds exactly the accepted prefix.

The random numbers: every round draws `2 * gamma + 1` uniforms (draft, accept, final) from the caller's
`numpy.random.Generator`, used or not, so PyTorch and ONNX consume the same stream. All probabilities are float64.
"""

import argparse
import json
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from staticlms.backend.onnx import OnnxBackend
from staticlms.models.static_lm.modeling_static_lm import StaticLMForCausalLM
from staticlms_research import input_variants


def softmax64(scores: np.ndarray) -> np.ndarray:
    """Row-wise softmax of `scores` in float64."""
    weights = np.exp(scores.astype(np.float64) - scores.max(axis=-1, keepdims=True))
    return weights / weights.sum(axis=-1, keepdims=True)


def draw(probs: np.ndarray, uniform: float) -> int:
    """The token of the inverse CDF of one distribution `probs` `(V,)` at `uniform`."""
    cumulative = np.cumsum(probs)
    # min: rounding can leave the total a hair under 1 and `uniform` above it.
    return int(min(np.searchsorted(cumulative, uniform * cumulative[-1], side='right'), len(probs) - 1))


def verify(
    target_scores: np.ndarray,
    drafts: np.ndarray,
    draft_probs: np.ndarray | None,
    accept_uniforms: np.ndarray,
    final_uniform: float,
) -> list[int]:
    """Check `drafts` against the target; return the accepted drafts followed by one more token.

    Args:
        target_scores: `(gamma + 1, V)` target scores for the tokens at the draft positions and the one after.
        drafts: `(gamma,)` drafted tokens.
        draft_probs: `(gamma, V)` float64 distributions the drafts were sampled from; `None` verifies greedily.
        accept_uniforms: `(gamma,)` draws in [0, 1) for the accept tests.
        final_uniform: Draw for the token after the accepted drafts.

    Returns:
        Between 1 and `gamma + 1` tokens.
    """
    out: list[int] = []
    if draft_probs is None:
        best = target_scores.argmax(axis=-1)
        for position, token in enumerate(drafts):
            if best[position] != token:
                break
            out.append(int(token))
        return [*out, int(best[len(out)])]
    probs = softmax64(target_scores)
    for position, token in enumerate(drafts):
        p, q = probs[position], draft_probs[position]
        if accept_uniforms[position] * q[token] >= p[token]:
            return [*out, draw(np.maximum(p - q, 0.0), final_uniform)]
        out.append(int(token))
    return [*out, draw(probs[len(drafts)], final_uniform)]


class Scorer(Protocol):
    def __call__(self, tokens: np.ndarray, confirmed: int, count: int) -> np.ndarray:
        """`(count, V)` float32 scores of the next token after each of the last `count` of `tokens` `(n,)`, of which
        the first `confirmed` are final."""
        ...

    def reset(self) -> None:
        """Forget the tokens of the last sequence (`draft_generate` calls it before each)."""
        ...


class TorchScorer:
    def __init__(self, model: StaticLMForCausalLM) -> None:
        self.model = model

    def reset(self) -> None:
        pass

    @torch.no_grad()
    def __call__(self, tokens: np.ndarray, confirmed: int, count: int) -> np.ndarray:
        logits = self.model(torch.from_numpy(tokens)[None].to(self.model.device)).logits[0, -count:]
        return logits.float().cpu().numpy()


class OnnxScorer:
    """Feeds the tokens not yet in the cache and keeps the confirmed ones."""

    def __init__(self, backend: OnnxBackend) -> None:
        if not backend.scores_chosen:
            raise ValueError("draft-and-verify needs a graph exported with export_onnx_model(..., scores='chosen')")
        self.backend = backend
        self.reset()

    def reset(self) -> None:
        self.backend.reset()
        self.cached = 0

    def __call__(self, tokens: np.ndarray, confirmed: int, count: int) -> np.ndarray:
        new = len(tokens) - self.cached
        scores = self.backend.score(
            tokens[None, self.cached :],
            np.arange(self.cached, len(tokens))[None],
            positions=np.arange(new - count, new)[None],
            commit=confirmed - self.cached,
        )
        self.cached = confirmed
        return scores[0]


def draft_generate(
    target: Scorer,
    draft: Scorer,
    prompt: np.ndarray,
    new_tokens: int,
    gamma: int,
    rng: np.random.Generator,
    greedy: bool = False,
) -> tuple[np.ndarray, list[int]]:
    """Continue `prompt` `(P,)` by `new_tokens` tokens; return the `(P + new_tokens,)` tokens and the number of drafts
    accepted in each round (one target call per round).

    The draft is scored again over the drafts of the round so far at each of its steps, which keeps its cache to the
    confirmed tokens; at the sizes P3 drafts with, its call cost is the per-call overhead, not the positions.
    """
    target.reset()
    draft.reset()
    seq = [int(t) for t in prompt]
    accepted: list[int] = []
    while len(seq) < len(prompt) + new_tokens:
        confirmed = len(seq)
        draws = rng.random(2 * gamma + 1)
        drafts: list[int] = []
        rows = []
        for j in range(gamma):
            scores = draft(np.array(seq + drafts, dtype=np.int64), confirmed, 1)[0]
            probs = softmax64(scores)
            rows.append(probs)
            drafts.append(int(scores.argmax()) if greedy else draw(probs, draws[j]))
        draft_probs = np.stack(rows)
        scores = target(np.array(seq + drafts, dtype=np.int64), confirmed, gamma + 1)
        new = verify(scores, np.array(drafts), None if greedy else draft_probs, draws[gamma : 2 * gamma], draws[-1])
        accepted.append(len(new) - 1)
        seq += new
    return np.array(seq[: len(prompt) + new_tokens], dtype=np.int64), accepted


class SwiGLUHead(nn.Module):
    def __init__(self, hidden: int, width: int) -> None:
        super().__init__()
        self.gate = nn.Linear(hidden, width, bias=False)
        self.up = nn.Linear(hidden, width, bias=False)
        self.down = nn.Linear(width, hidden, bias=False)
        nn.init.zeros_(self.down.weight)

    def forward(self, states: torch.Tensor) -> torch.Tensor:
        return states + self.down(F.silu(self.gate(states)) * self.up(states))


class SpecHeads(nn.Module):
    """`k` heads on a trunk; kept outside the model, never saved with it. Head i (from 1) predicts the token i + 1
    after the position it reads."""

    def __init__(self, model: StaticLMForCausalLM, k: int) -> None:
        super().__init__()
        tc = model.config.get_text_config()
        width = getattr(tc, 'intermediate_size', None) or getattr(tc, 'n_inner', None) or 4 * tc.hidden_size
        self.heads = nn.ModuleList(SwiGLUHead(tc.hidden_size, width) for _ in range(k))

    def scores(self, model: StaticLMForCausalLM, states: torch.Tensor, k: int | None = None) -> torch.Tensor:
        """`(k, ..., V)` scores of the first `k` heads (all by default) at `states` `(..., H)`."""
        moved = torch.stack([head(states) for head in self.heads[:k]])
        return model.lm_head(moved, model.output_table)


def head_loss(model: StaticLMForCausalLM, heads: SpecHeads, input_ids: torch.Tensor) -> torch.Tensor:
    """Mean over heads of the token cross-entropy of head i at position t against token t + 1 + i, over the positions
    that have one. The trunk runs without gradient."""
    k = len(heads.heads)
    if k < 1:
        raise ValueError('head_loss needs at least 1 head')
    if input_ids.shape[1] <= k + 1:
        raise ValueError(f'head_loss with {k} heads needs sequence length T > {k + 1}, got T={input_ids.shape[1]}')
    with torch.no_grad():
        states = model.model(input_ids, use_cache=False).last_hidden_state
    losses = []
    for i, head in enumerate(heads.heads, start=1):
        logits = model.lm_head(head(states[:, : -1 - i]), model.output_table)
        losses.append(F.cross_entropy(logits.flatten(0, 1).float(), input_ids[:, 1 + i :].flatten()))
    return torch.stack(losses).mean()


def train_heads(
    model: StaticLMForCausalLM, heads: SpecHeads, batches: list[torch.Tensor], steps: int, lr: float
) -> list[float]:
    """Train only `heads` with Adam on `batches` `(B, T)` (cycled), `steps` steps; return the loss of each step.

    Freezes the trunk (`requires_grad_(False)`, evaluation mode): Medusa-1, so the model's outputs do not change.
    """
    model.eval().requires_grad_(False)
    optimizer = torch.optim.Adam(heads.parameters(), lr=lr)
    losses = []
    for step in range(steps):
        loss = head_loss(model, heads, batches[step % len(batches)])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    return losses


@torch.no_grad()
def heads_generate(
    model: StaticLMForCausalLM,
    heads: SpecHeads,
    prompt: np.ndarray,
    new_tokens: int,
    rng: np.random.Generator,
    greedy: bool = False,
    k: int | None = None,
) -> tuple[np.ndarray, list[int]]:
    """Continue `prompt` `(P,)` by `new_tokens` tokens with the first `k` heads (all by default); return the tokens and
    the drafts accepted in each round after the first (which only reads the prompt and has none).

    One forward per round, with no cache: over the confirmed tokens and the drafts. It scores every draft position for
    verification, and the heads read the state at the last accepted position for the next drafts, so all heads run at
    all k + 1 positions as in design section 1.3 (here only the one that is kept is scored).
    """
    k = len(heads.heads) if k is None else k
    if not 1 <= k <= len(heads.heads):
        raise ValueError(f'heads_generate needs 1 <= k <= {len(heads.heads)}, got {k}')
    seq = [int(t) for t in prompt]
    drafts = np.empty(0, dtype=np.int64)
    draft_probs = np.empty((0, 0))
    accepted: list[int] = []
    while len(seq) < len(prompt) + new_tokens:
        confirmed = len(seq)
        draws = rng.random(2 * k + 1)
        ids = torch.tensor([seq + drafts.tolist()], device=model.device)
        states = model.model(ids, use_cache=False).last_hidden_state[0]
        scores = model.lm_head(states[confirmed - 1 :], model.output_table).float().cpu().numpy()
        new = verify(scores, drafts, None if greedy else draft_probs, draws[k : 2 * k][: len(drafts)], draws[-1])
        if len(drafts):
            accepted.append(len(new) - 1)
        seq += new
        head_scores = heads.scores(model, states[confirmed - 1 + len(new) - 1], k).float().cpu().numpy()
        draft_probs = softmax64(head_scores)
        drafts = np.array(
            [
                int(s.argmax()) if greedy else draw(q, draws[i])
                for i, (s, q) in enumerate(zip(head_scores, draft_probs))
            ],
            dtype=np.int64,
        )
    return np.array(seq[: len(prompt) + new_tokens], dtype=np.int64), accepted


def draft_stats(
    target: Scorer, draft: Scorer, prompts: np.ndarray, new_tokens: int, gamma: int, seed: int, greedy: bool
) -> dict[str, Any]:
    """Acceptance of `draft` for `target` over `prompts` `(N, P)`: drafts accepted per round, tokens per target call
    (accepted + 1), and the share of drafts accepted, each a mean over rounds, with the rounds counted."""
    rng = np.random.default_rng(seed)
    rounds: list[int] = []
    for prompt in prompts:
        rounds += draft_generate(target, draft, prompt, new_tokens, gamma, rng, greedy)[1]
    accepted = np.array(rounds, dtype=np.float64)
    return {
        'gamma': gamma,
        'greedy': greedy,
        'prompts': len(prompts),
        'rounds': len(rounds),
        'accepted_per_round': float(accepted.mean()),
        'tokens_per_call': float(accepted.mean() + 1),
        'draft_acceptance': float(accepted.mean() / gamma),
    }


def main(argv: list[str] | None = None) -> None:
    """`draft TARGET DRAFT --prompts prompts.npz`: the draft-model baseline's acceptance (pilot Q3) as JSON."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest='command', required=True)
    command = commands.add_parser('draft', help="A draft model's acceptance for a target, over gen_eval's prompts.")
    command.add_argument('target')
    command.add_argument('draft')
    command.add_argument('--prompts', type=Path, required=True, help='The prompts file of gen_eval prompts.')
    command.add_argument('--count', type=int, default=200)
    command.add_argument('--new_tokens', type=int, default=256)
    command.add_argument('--gamma', type=int, nargs='+', default=[3])
    command.add_argument('--greedy', action='store_true')
    command.add_argument('--backend', choices=('torch', 'onnx'), default='torch')
    command.add_argument('--seed', type=int, default=0)
    args = parser.parse_args(argv)
    input_variants.register()
    prompts = np.load(args.prompts)['prompts'][: args.count]

    def scorer(path: str) -> Scorer:
        if args.backend == 'onnx':
            return OnnxScorer(OnnxBackend.from_pretrained(path, num_threads=1))
        return TorchScorer(StaticLMForCausalLM.from_pretrained(path).eval())

    target, draft = scorer(args.target), scorer(args.draft)
    for gamma in args.gamma:
        print(json.dumps(draft_stats(target, draft, prompts, args.new_tokens, gamma, args.seed, args.greedy)))


if __name__ == '__main__':
    main()
