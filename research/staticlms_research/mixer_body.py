"""The research mixers of the P1 architecture exploration (round 2; research prototypes), for staticlms' `mixer_body`
(`staticlms.models.mixer_body`).

staticlms' `mixer_body` holds RWKV-7 (`rwkv7`). Importing this module adds the other mixers to its `MIXERS`: `conv`
(LFM2's gated short convolution), `mlstm` (xLSTM 7B's mLSTM), `delta` (a gated delta rule with a decay per channel, the
recurrence of Kimi Delta Attention without its short convolutions) and `hymba` (Hymba-type parallel heads: attention
beside `delta`'s recurrence; the one mixer whose step reads a cache). Every mixer keeps a state of fixed size, except
`hymba`'s attention heads. Each has two forms written from its paper's equations: `forward` over a whole block and
`step`, one position from a state, which `MixerStep` strings into an exported decode step. `delta` shares RWKV-7's
`dplr_chunked`.
"""

from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from staticlms.models.mixer_body.modeling_mixer_body import (
    MIXERS,
    NORMS,
    LowRank,
    MixerBody,
    MixerBodyConfig,
    MixerStep,
    Shared,
    State,
    decay_init,
    dplr_chunked,
    dplr_step,
    heads,
    log_decay,
    merge,
)


class ShortConv(nn.Module):
    """LFM2's gated short convolution (arXiv 2511.23404, section 2.2): from the input three projections b, c, h;
    a depthwise causal convolution of b * h; the output is out(c * conv). State: the last `kernel - 1` values of
    b * h."""

    def __init__(self, config: MixerBodyConfig, index: int) -> None:
        super().__init__()
        d, self.kernel = config.hidden_size, config.conv_kernel
        self.in_proj = nn.Linear(d, 3 * d, bias=False)
        self.conv = nn.Conv1d(d, d, self.kernel, groups=d, bias=False)
        self.out_proj = nn.Linear(d, d, bias=False)

    def initial_state(self, x: torch.Tensor) -> State:
        return (x.new_zeros(x.shape[0], x.shape[-1], self.kernel - 1),)

    def forward(self, x: torch.Tensor, shared: Shared) -> torch.Tensor:
        b, c, h = self.in_proj(x).transpose(-1, -2).chunk(3, dim=-2)
        out = self.conv(F.pad(b * h, (self.kernel - 1, 0)))
        return self.out_proj((c * out).transpose(-1, -2))

    def step(self, x: torch.Tensor, state: State, shared: Shared) -> tuple[torch.Tensor, State]:
        b, c, h = self.in_proj(x).chunk(3, dim=-1)
        window = torch.cat([state[0], (b * h)[:, :, None]], dim=-1)
        out = (window * self.conv.weight[:, 0]).sum(-1)
        return self.out_proj(c * out), (window[:, :, 1:],)


class CausalConv(nn.Module):
    """A depthwise causal convolution of kernel 4 with a bias, then SiLU: the short convolution in front of the
    q and k of xLSTM's original mLSTM block (arXiv 2405.04517, section 2.4) and of the q, k, v of Mamba-type and
    Gated DeltaNet layers. State: the last 3 inputs."""

    KERNEL = 4

    def __init__(self, width: int) -> None:
        super().__init__()
        self.conv = nn.Conv1d(width, width, self.KERNEL, groups=width)

    def initial_state(self, x: torch.Tensor, width: int) -> State:
        return (x.new_zeros(x.shape[0], width, self.KERNEL - 1),)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.silu(self.conv(F.pad(x.transpose(-1, -2), (self.KERNEL - 1, 0))).transpose(-1, -2))

    def step(self, x: torch.Tensor, state: State) -> tuple[torch.Tensor, State]:
        window = torch.cat([state[0], x[:, :, None]], dim=-1)
        assert self.conv.bias is not None
        return F.silu((window * self.conv.weight[:, 0]).sum(-1) + self.conv.bias), (window[:, :, 1:],)


def soft_cap(x: torch.Tensor, cap: float) -> torch.Tensor:
    return cap * torch.tanh(x / cap)


class HeadNorm(nn.Module):
    """A normalisation over each head's values with a weight per channel and no bias: a LayerNorm (xLSTM's
    multi-head norm) or an RMSNorm (`delta`, `hymba`)."""

    def __init__(self, heads: int, width: int, center: bool = True, eps: float = 1e-6) -> None:
        super().__init__()
        self.heads, self.center, self.eps = heads, center, eps
        self.weight = nn.Parameter(torch.ones(width))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """`x` `(..., heads * head width)`."""
        h = x.unflatten(-1, (self.heads, -1)).float()
        if self.center:
            h = h - h.mean(-1, keepdim=True)
        h = h * torch.rsqrt(h.square().mean(-1, keepdim=True) + self.eps)
        return h.flatten(-2).to(x.dtype) * self.weight


class MLSTM(nn.Module):
    """The mLSTM cell in xLSTM 7B's block (arXiv 2503.13427, section 3; 2405.04517, section 2.3): per head a matrix
    memory C (d_qk x d_v), a normaliser n and a stabiliser m, scalar gates per head (exponential input gate, sigmoid
    forget gate, both soft-capped at 15), d_qk = head_dim / 2, then a multi-head LayerNorm and a sigmoid output gate.
    q and k read the input through `CausalConv`, as in the original block (the 7B block dropped it for speed at
    scale, at a cost in quality that grows as the model shrinks: 2503.13427, Table 2); v, the gates and the output
    gate read the input itself.

        m_t = max(log f_t + m_{t-1}, i_t);  C_t = exp(log f_t + m_{t-1} - m_t) C_{t-1} + exp(i_t - m_t) k_t v_t^T
        n_t likewise with k_t;  h_t = C_t^T q_t / max(|n_t^T q_t|, exp(-m_t)),  q scaled by d_qk^-1/2

    `forward` uses the parallel (quadratic) form, which at 512 positions costs as much as attention; the state
    starts at C = 0, n = 0, m = 0, as in the xLSTM code."""

    GATE_CAP = 15.0

    def __init__(self, config: MixerBodyConfig, index: int) -> None:
        super().__init__()
        d = config.hidden_size
        self.heads = d // config.head_dim
        self.qk = config.head_dim // 2
        self.conv = CausalConv(d)
        self.qk_proj = nn.Linear(d, 2 * self.heads * self.qk, bias=False)
        self.vo = nn.Linear(d, 2 * d, bias=False)
        self.gates = nn.Linear(d, 2 * self.heads)
        self.norm = HeadNorm(self.heads, d)
        self.out_proj = nn.Linear(d, d, bias=False)

    def reset_parameters(self) -> None:
        # The xLSTM 7B initialisation of the gate biases: input gate -10, forget gate 3 to 6 across heads.
        with torch.no_grad():
            self.gates.bias[: self.heads] = -10.0
            self.gates.bias[self.heads :] = torch.linspace(3.0, 6.0, self.heads)

    def _project(self, x: torch.Tensor, convolved: torch.Tensor) -> tuple[torch.Tensor, ...]:
        q, k = self.qk_proj(convolved).chunk(2, dim=-1)
        v, o = self.vo(x).chunk(2, dim=-1)
        i, f = soft_cap(self.gates(x).float(), self.GATE_CAP).chunk(2, dim=-1)
        return q, k, v, o, i, F.logsigmoid(f)

    def initial_state(self, x: torch.Tensor) -> State:
        b, h = x.shape[0], self.heads
        memory = (x.new_zeros(b, h, self.qk, x.shape[-1] // h), x.new_zeros(b, h, self.qk), x.new_zeros(b, h))
        return (*self.conv.initial_state(x, x.shape[-1]), *memory)

    def forward(self, x: torch.Tensor, shared: Shared) -> torch.Tensor:
        q, k, v, o, i, log_f = self._project(x, self.conv(x))
        q, k, v = (heads(t, t.shape[-1] // self.heads) for t in (q, k, v))
        cum = log_f.transpose(1, 2).cumsum(-1)  # (B, heads, T)
        t = x.shape[1]
        causal = torch.ones(t, t, dtype=torch.bool, device=x.device).tril()
        log_d = (cum[..., :, None] - cum[..., None, :] + i.transpose(1, 2)[..., None, :]).masked_fill(
            ~causal, -torch.inf
        )
        m = torch.maximum(cum, log_d.amax(-1))  # the initial state's m = 0 enters as cum
        # In float32 under bf16 autocast too, as the decode step and `dplr_chunked` compute.
        with torch.autocast(x.device.type, enabled=False):
            weights = (q.float() @ k.float().transpose(-1, -2)) * self.qk**-0.5 * torch.exp(log_d - m[..., None])
            denominator = torch.maximum(weights.sum(-1).abs(), torch.exp(-m)) + 1e-6
            h = merge((weights @ v.float()) / denominator[..., None]).to(x.dtype)
        return self.out_proj(torch.sigmoid(o) * self.norm(h))

    def step(self, x: torch.Tensor, state: State, shared: Shared) -> tuple[torch.Tensor, State]:
        convolved, conv_state = self.conv.step(x, state[:1])
        c, n, m_old = state[1:]
        q, k, v, o, i, log_f = self._project(x, convolved)
        q, k, v = (heads(t, t.shape[-1] // self.heads) for t in (q, k, v))
        m = torch.maximum(log_f + m_old, i)
        f_act, i_act = torch.exp(log_f + m_old - m), torch.exp(i - m)
        c = f_act[..., None, None] * c + i_act[..., None, None] * (k[..., :, None] * v[..., None, :])
        n = f_act[..., None] * n + i_act[..., None] * k
        q = q * self.qk**-0.5
        numerator = (q[..., None, :] @ c)[..., 0, :]
        denominator = torch.maximum((q[..., None, :] @ n[..., None])[..., 0, 0].abs(), torch.exp(-m)) + 1e-6
        h = merge(numerator / denominator[..., None])
        return self.out_proj(torch.sigmoid(o) * self.norm(h)), (*conv_state, c, n, m)


class GatedDelta(nn.Module):
    """A gated delta rule with a decay per channel (Kimi Delta Attention's recurrence, arXiv 2510.26692 section 3,
    after Gated DeltaNet, arXiv 2412.06464), without the short convolutions on q, k, v: those bodies alternate it
    with `conv` layers instead. Per head, with q and k L2-normalised and beta_t = sigmoid(.) per head,

        S_t = S_{t-1} diag(w_t) (I - beta_t k_t k_t^T) + beta_t v_t k_t^T,   o_t = S_t q_t / sqrt(d)

    w_t as RWKV-7's decay (low-rank, in (exp(-0.607), 1)); output: an RMSNorm per head times sigmoid(x W_g)."""

    def __init__(
        self,
        config: MixerBodyConfig,
        index: int,
        heads_count: int | None = None,
        gated: bool = True,
        convolved: bool = False,
    ) -> None:
        super().__init__()
        d, self.head_dim = config.hidden_size, config.head_dim
        self.heads = heads_count or d // self.head_dim
        self.width = self.heads * self.head_dim
        assert config.mixers is not None
        self.depth = index / max(1, len(config.mixers) - 1)
        self.qkv = nn.Linear(d, 3 * self.width, bias=False)
        # Inside `ParallelHeads`, q, k and v pass a short convolution, as the Mamba heads of Hymba do.
        self.conv = CausalConv(3 * self.width) if convolved else None
        self.beta = nn.Linear(d, self.heads)
        self.w0, self.w_lora = nn.Parameter(torch.zeros(self.width)), LowRank(d, config.lora_rank, self.width)
        # Standing alone: its own norm, output gate and projection; inside `ParallelHeads`: the recurrence only.
        self.gated = gated
        if gated:
            self.gate = nn.Linear(d, d, bias=False)
            self.norm = HeadNorm(self.heads, d, center=False)
            self.out_proj = nn.Linear(d, d, bias=False)

    def reset_parameters(self) -> None:
        with torch.no_grad():
            self.w0.copy_(decay_init(self.width, self.head_dim, self.depth))
            self.beta.bias.zero_()

    def _inputs(self, x: torch.Tensor, qkv: torch.Tensor) -> tuple[torch.Tensor, ...]:
        q, k, v = qkv.chunk(3, dim=-1)
        q, k = (merge(F.normalize(heads(t, self.head_dim).float(), dim=-1)) for t in (q, k))
        beta = torch.sigmoid(self.beta(x).float()).repeat_interleave(self.head_dim, dim=-1)
        log_w = log_decay(self.w0 + self.w_lora(x, torch.tanh))
        inputs = (q * self.head_dim**-0.5, k, v * beta, log_w, -log_w.exp() * k, beta * k)
        return tuple(heads(t, self.head_dim) for t in inputs)

    def initial_state(self, x: torch.Tensor) -> State:
        conv = self.conv.initial_state(x, 3 * self.width) if self.conv is not None else ()
        return (*conv, x.new_zeros(x.shape[0], self.heads, self.head_dim, self.head_dim))

    def recur(self, x: torch.Tensor) -> torch.Tensor:
        """The recurrence's outputs o_t over a block, heads merged."""
        qkv = self.qkv(x)
        qkv = self.conv(qkv) if self.conv is not None else qkv
        return merge(dplr_chunked(*self._inputs(x, qkv))).to(x.dtype)

    def step_recur(self, x: torch.Tensor, state: State) -> tuple[torch.Tensor, State]:
        qkv, conv_state = self.qkv(x), state[:0]
        if self.conv is not None:
            qkv, conv_state = self.conv.step(qkv, state[:1])
        out, s = dplr_step(state[-1], *self._inputs(x, qkv))
        return merge(out).to(x.dtype), (*conv_state, s)

    def forward(self, x: torch.Tensor, shared: Shared) -> torch.Tensor:
        return self.out_proj(self.norm(self.recur(x)) * torch.sigmoid(self.gate(x)))

    def step(self, x: torch.Tensor, state: State, shared: Shared) -> tuple[torch.Tensor, State]:
        out, new = self.step_recur(x, state)
        return self.out_proj(self.norm(out) * torch.sigmoid(self.gate(x))), new


class ParallelHeads(nn.Module):
    """Hymba's parallel mixing (arXiv 2411.13676, section 2) in the split-width form of Meta's intra-layer hybrid
    (arXiv 2510.04800): half the heads (rounded down, at least one) are causal softmax attention without positional
    encoding, the rest run `GatedDelta`'s recurrence, both on the same input; the heads are concatenated, normalised
    per head (RMSNorm) and projected. The attention heads keep a key/value cache, so the step grows with position;
    the decode step reads it from buffers the caller fills (as staticlms' exported Transformer steps do). Not taken
    from Hymba: its 128 meta tokens (a learned prefix, a change of input as much as of body), its key/value sharing
    between layers and its sliding windows (a window of 1,024 is full attention at our 512 positions)."""

    caches = 2
    """The first states are cache buffers: the step returns the new position's keys and values, not the buffers."""

    def __init__(self, config: MixerBodyConfig, index: int) -> None:
        super().__init__()
        d, self.head_dim = config.hidden_size, config.head_dim
        total = d // self.head_dim
        self.attention_heads = max(1, total // 2)
        self.delta = GatedDelta(config, index, heads_count=total - self.attention_heads, gated=False, convolved=True)
        self.qkv = nn.Linear(d, 3 * self.attention_heads * self.head_dim, bias=False)
        self.norm = HeadNorm(total, d, center=False)
        self.out_proj = nn.Linear(d, d, bias=False)

    def initial_state(self, x: torch.Tensor) -> State:
        buffer = x.new_zeros(x.shape[0], self.attention_heads, 0, self.head_dim)
        return (buffer, buffer, *self.delta.initial_state(x))

    def forward(self, x: torch.Tensor, shared: Shared) -> torch.Tensor:
        q, k, v = (heads(t, self.head_dim) for t in self.qkv(x).chunk(3, dim=-1))
        attended = merge(F.scaled_dot_product_attention(q, k, v, is_causal=True))
        return self.out_proj(self.norm(torch.cat([attended, self.delta.recur(x)], dim=-1)))

    def step(self, x: torch.Tensor, state: State, shared: Shared) -> tuple[torch.Tensor, State]:
        from staticlms.backend.onnx import _attend

        q, k, v = (heads(t, self.head_dim)[:, :, None] for t in self.qkv(x).chunk(3, dim=-1))
        new_bias = x.new_zeros(x.shape[0], 1, 1, 1)
        attended = _attend(q * self.head_dim**-0.5, k, v, state[0], state[1], shared['past_bias'], new_bias)[:, 0]
        recurrent, delta_state = self.delta.step_recur(x, state[2:])
        out = self.out_proj(self.norm(torch.cat([attended, recurrent], dim=-1)))
        return out, (k, v, *delta_state)


MIXERS.update({'conv': ShortConv, 'mlstm': MLSTM, 'delta': GatedDelta, 'hymba': ParallelHeads})
NORMS.append(HeadNorm)


def decode(step: MixerStep, input_ids: torch.Tensor) -> torch.Tensor:
    """The scores `(B, T, V)` of `input_ids` `(B, T)` fed one position at a time through `step` from its initial
    states, cache buffers growing by one position per step."""
    states = step.initial_states(input_ids.shape[0])
    bias = input_ids.new_zeros(input_ids.shape[0], 0, dtype=torch.float32)
    scores = []
    for t in range(input_ids.shape[1]):
        out = step(input_ids[:, t : t + 1], *([bias] if step.has_cache else []), *states)
        scores.append(out[0])
        states = [
            torch.cat([old, new], dim=2) if cache else new
            for old, new, cache in zip(states, out[1:], step.cache_flags, strict=True)
        ]
        bias = F.pad(bias, (0, 1))
    return torch.stack(scores, dim=1)


def body_parameters(config: MixerBodyConfig) -> int:
    """Parameters of the body of `config`, built on the meta device."""
    with torch.device('meta'):
        return sum(p.numel() for p in MixerBody(config).parameters())


def matched_intermediate(config: dict[str, Any], target: int) -> int:
    """The `intermediate_size` whose body comes nearest `target` parameters (the smaller width on a tie)."""

    def count(width: int) -> int:
        return body_parameters(MixerBodyConfig(**{**config, 'intermediate_size': width}))

    # The count grows linearly in the width: two points fix the line.
    base, slope = count(1), count(2) - count(1)
    guess = 1 + round((target - base) / slope)
    return min((w for w in (guess - 1, guess, guess + 1) if w >= 1), key=lambda w: (abs(count(w) - target), w))
