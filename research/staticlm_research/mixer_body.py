"""Bodies of constant-cost sequence mixers for `StaticLMForCausalLM`'s `text_config` (round 2 of the P1 architecture
exploration; research prototypes).

`text_config` `{"model_type": "mixer_body", "mixers": ["conv", "delta", ...], ...}` builds a pre-norm residual
stack: per layer `x + mixer(norm(x))`, then `x + ffn(norm(x))`, then a final RMSNorm. Every mixer keeps a state of
fixed size, so a decode step costs the same at every position, except `hymba`, whose attention heads read a cache. Each mixer has two
forms written from its paper's equations: `forward` over a whole block (the state starts at zero for each sequence)
and `step`, one position from a state, which `MixerStep` strings into an exported decode step. The tests hold the
two equal.

Mixers: `conv` (LFM2's gated short convolution), `mlstm` (xLSTM 7B's mLSTM), `rwkv7` (RWKV-7's time mix), `delta`
(a gated delta rule with a decay per channel, the recurrence of Kimi Delta Attention without its short convolutions)
and `hymba` (Hymba-type parallel heads: attention beside `delta`'s recurrence; the one mixer whose step reads a
cache). The delta-rule mixers share `dplr_chunked`, a chunked form of the diagonal-plus-low-rank recurrence
in plain PyTorch, so that they train without a compiled kernel. On CUDA, `rwkv7_kernel='fla'` trains `rwkv7` with
flash-linear-attention's chunked kernel instead (`fla_rwkv7`; the optional `fla-core`).
"""

from typing import Any, Protocol, cast

import torch
import torch.nn.functional as F
from huggingface_hub.dataclasses import strict
from torch import nn
from transformers import PreTrainedConfig, PreTrainedModel
from transformers.modeling_outputs import BaseModelOutputWithPast

from staticlm import StaticLMForCausalLM

State = tuple[torch.Tensor, ...]
Shared = dict[str, torch.Tensor]
"""Values a layer leaves for the layers after it at the same positions (RWKV-7's first value)."""


class Mixer(Protocol):
    """What a layer's mixer offers (`MIXERS`); a feed-forward block (`FFNS`) offers the same without `shared`."""

    def initial_state(self, x: torch.Tensor) -> State: ...

    def __call__(self, x: torch.Tensor, shared: Shared) -> torch.Tensor: ...

    def step(self, x: torch.Tensor, state: State, shared: Shared) -> tuple[torch.Tensor, State]: ...


class FeedForward(Protocol):
    def initial_state(self, x: torch.Tensor) -> State: ...

    def __call__(self, x: torch.Tensor) -> torch.Tensor: ...

    def step(self, x: torch.Tensor, state: State) -> tuple[torch.Tensor, State]: ...


CHUNK = 16
"""Positions per chunk of `dplr_chunked`. With a log decay of at least -exp(-0.5) per position (RWKV-7's range,
also used by `delta`), the decay inverted within a chunk stays below exp(16 x 0.61) = 1.6e4, safe in float32."""


@strict
class MixerBodyConfig(PreTrainedConfig):
    """Configuration of a `MixerBody`.

    Attributes:
        mixers: The mixer of each layer, a key of `MIXERS`.
        hidden_size: Width of the residual stream.
        intermediate_size: Width of each layer's feed-forward block.
        ffn: `swiglu`, or `rwkv` (RWKV's token-shifted squared-ReLU channel mix).
        head_dim: Width of a head of the matrix-state mixers.
        conv_kernel: Kernel of the short convolutions.
        lora_rank: Rank of the low-rank projections of RWKV-7's decay, in-context rate and value residual and of
            `delta`'s decay; RWKV-7's gate takes twice this rank.
        max_position_embeddings: Longest sequence accepted; it sets the block size of `staticlm train`.
        rwkv7_kernel: How the `rwkv7` mixers compute their recurrence over a block on a CUDA device, in training and
            in evaluation alike: `dplr_chunked` (plain PyTorch, float32) or `fla` (flash-linear-attention's chunked
            Triton kernel `chunk_rwkv7`, in the inputs' dtype: bfloat16 under autocast). Off CUDA, and in the
            decode step, the mixers use the plain PyTorch forms, which compute the same recurrence, so a model
            trained with `fla` scores on a CPU within the kernels' rounding of its CUDA scores.
        deep_embed: RWKV-8's DeepEmbed on every layer's feed-forward output (`DeepEmbed`): `''` none (the
            default), `static` a multiplier computed from the body's input, `learned` a learned row per token,
            which needs the token ids beside the inputs (`staticlm_research.rwkv8`'s `static_ids` input).
        deep_embed_vocab: Rows of the `learned` DeepEmbed table: the model's vocabulary size (not checked here; a
            smaller table fails at the lookup).
    """

    model_type = 'mixer_body'

    mixers: list[str] | None = None
    hidden_size: int = 256
    intermediate_size: int = 683
    ffn: str = 'swiglu'
    head_dim: int = 64
    conv_kernel: int = 3
    lora_rank: int = 32
    max_position_embeddings: int = 512
    rwkv7_kernel: str = 'dplr_chunked'
    deep_embed: str = ''
    deep_embed_vocab: int = 0

    @property
    def num_hidden_layers(self) -> int:
        return len(self.mixers or ())

    def validate_architecture(self) -> None:
        # None is the default a bare config takes (staticlm builds one to read the defaults); a body needs mixers.
        unknown = sorted(set(self.mixers or ()) - set(MIXERS))
        if self.mixers == [] or unknown:
            raise ValueError(f'mixers must name mixers of {sorted(MIXERS)}, got {self.mixers}')
        if self.ffn not in FFNS:
            raise ValueError(f'ffn must be one of {sorted(FFNS)}, got {self.ffn!r}')
        if self.rwkv7_kernel not in RWKV7_KERNELS:
            raise ValueError(f'rwkv7_kernel must be one of {sorted(RWKV7_KERNELS)}, got {self.rwkv7_kernel!r}')
        if self.deep_embed not in DEEP_EMBEDS:
            raise ValueError(f'deep_embed must be one of {list(DEEP_EMBEDS)}, got {self.deep_embed!r}')
        if self.deep_embed == 'learned' and self.deep_embed_vocab < 1:
            raise ValueError(f'deep_embed=learned needs deep_embed_vocab, got {self.deep_embed_vocab}')
        if self.hidden_size % self.head_dim:
            raise ValueError(f'hidden_size {self.hidden_size} is not a multiple of head_dim {self.head_dim}')
        for name in ('hidden_size', 'intermediate_size', 'head_dim', 'conv_kernel', 'lora_rank'):
            if getattr(self, name) < 1:
                raise ValueError(f'{name} must be positive, got {getattr(self, name)}')


def token_shift(x: torch.Tensor) -> torch.Tensor:
    """`x` `(B, T, H)` moved one position later, zeros at the first position."""
    return F.pad(x, (0, 0, 1, -1))


# The delta-rule recurrence shared by `rwkv7` and `delta`, per head, with the state S (d_v x d_k):
#     S_t = S_{t-1} (diag(w_t) + a_t b_t^T) + v_t k_t^T,    o_t = S_t q_t
# (RWKV-7, arXiv 2503.14456, eq. 17; the gated delta rule of arXiv 2412.06464 and 2510.26692 is the case
# a_t = -w_t * k_t, b_t = beta_t k_t). All tensors are (B, heads, T, d); `log_w` is log w_t.


def dplr_step(state: torch.Tensor, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, log_w: torch.Tensor,
              a: torch.Tensor, b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:  # fmt: skip
    """One position: `state` `(B, heads, d_v, d_k)`, the rest `(B, heads, d)`; returns o_t and S_t."""
    # Products with the state as MatMul: one graph node each in the exported step.
    sa = state @ a[..., None]
    state = state * log_w.exp()[..., None, :] + sa * b[..., None, :] + v[..., :, None] * k[..., None, :]
    return (state @ q[..., None])[..., 0], state


def dplr_chunked(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, log_w: torch.Tensor, a: torch.Tensor,
                 b: torch.Tensor) -> torch.Tensor:  # fmt: skip
    """The outputs o_t of a whole sequence from S_0 = 0, in chunks of `CHUNK` positions (float32).

    Within a chunk, with G_t the cumulative log decay from the chunk's start, the unknowns x_t = S_{t-1} a_t solve a
    unit lower-triangular system (the WY form of the delta rule): x = (I - L)^-1 (A S_0^T + M v), L_ts = <a~_t, b~_s>
    and M_ts = <a~_t, k~_s> for s < t, where a~ = a e^{G_{t-1}}, b~ = b e^{-G_s}, k~ = k e^{-G_s}. The outputs and the
    chunk's last state follow from x by matrix products. Only the carry of S from chunk to chunk is a loop.
    """
    batch, heads, length, _ = q.shape
    pad = -length % CHUNK
    with torch.autocast(q.device.type, enabled=False):
        q, k, v, log_w, a, b = (F.pad(t.float(), (0, 0, 0, pad)) for t in (q, k, v, log_w, a, b))
        n = (length + pad) // CHUNK
        q, k, v, log_w, a, b = (t.unflatten(2, (n, CHUNK)) for t in (q, k, v, log_w, a, b))
        g = log_w.cumsum(-2)
        g_last = g[..., -1:, :]
        a_t, q_t = a * (g - log_w).exp(), q * g.exp()
        b_t, k_t = b * (-g).exp(), k * (-g).exp()
        strict_lower = torch.ones(CHUNK, CHUNK, dtype=torch.bool, device=q.device).tril(-1)
        lower = torch.ones(CHUNK, CHUNK, dtype=torch.bool, device=q.device).tril()
        eye = torch.eye(CHUNK, device=q.device)
        system = eye - (a_t @ b_t.transpose(-1, -2)).masked_fill(~strict_lower, 0)
        solve = torch.linalg.solve_triangular(system, eye.expand_as(system).contiguous(), upper=False)
        x_v = solve @ ((a_t @ k_t.transpose(-1, -2)).masked_fill(~strict_lower, 0) @ v)
        x_s = solve @ a_t  # x = x_v + x_s S_0^T
        qb = (q_t @ b_t.transpose(-1, -2)).masked_fill(~lower, 0)
        qk = (q_t @ k_t.transpose(-1, -2)).masked_fill(~lower, 0)
        b_end, k_end = b * (g_last - g).exp(), k * (g_last - g).exp()
        state = q.new_zeros(batch, heads, v.shape[-1], k.shape[-1])
        outputs = []
        for i in range(n):
            x = x_v[:, :, i] + x_s[:, :, i] @ state.transpose(-1, -2)
            outputs.append(q_t[:, :, i] @ state.transpose(-1, -2) + qb[:, :, i] @ x + qk[:, :, i] @ v[:, :, i])
            state = (
                state * g_last[:, :, i].exp()
                + x.transpose(-1, -2) @ b_end[:, :, i]
                + v[:, :, i].transpose(-1, -2) @ k_end[:, :, i]
            )
        return torch.stack(outputs, 2).flatten(2, 3)[:, :, :length]


RWKV7_KERNELS = ('dplr_chunked', 'fla')
"""The values of `MixerBodyConfig.rwkv7_kernel`."""


def fla_rwkv7(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, log_w: torch.Tensor, a: torch.Tensor,
              b: torch.Tensor) -> torch.Tensor:  # fmt: skip
    """`dplr_chunked`'s outputs by flash-linear-attention's `chunk_rwkv7` (CUDA and Triton only), with every tensor
    `(B, T, heads, d)` instead of `(B, heads, T, d)`.

    `log_w` stays in float32; the rest go in `q`'s dtype (bf16 under autocast; in float32, FLA's products round
    to TF32 and it warns). FLA's default chunks of 16 positions: the chunks of 64 that FLA's own RWKV-7 layer asks
    for (`safe_gate`, `lower_bound`, `chunk_size=64`) made the recurrence 5.8x slower on an A100 (164.6 against
    28.2 ms forward and backward per layer at 128 x 2,048 x 4 heads).

    Raises:
        ImportError: Without flash-linear-attention's kernels.
    """
    try:
        from fla.ops.rwkv7 import chunk_rwkv7
    except ImportError as error:
        raise ImportError(
            "rwkv7_kernel='fla' needs flash-linear-attention's kernels: pip install 'fla-core>=0.6.0,<0.7' (or the "
            "staticlm extra 'fla'), on a machine with CUDA and Triton"
        ) from error
    k, v, a, b = (t.to(q.dtype) for t in (k, v, a, b))
    out, _ = chunk_rwkv7(q, log_w.float(), k, v, a, b, scale=1.0)
    return out


def heads(x: torch.Tensor, head_dim: int) -> torch.Tensor:
    """`(B, T, heads * d)` as `(B, heads, T, d)`, or `(B, heads * d)` as `(B, heads, d)`."""
    x = x.unflatten(-1, (-1, head_dim))
    return x.transpose(1, 2) if x.dim() == 4 else x


def merge(x: torch.Tensor) -> torch.Tensor:
    """The inverse of `heads`."""
    return x.transpose(1, 2).flatten(2) if x.dim() == 4 else x.flatten(1)


def decay_init(width: int, head_dim: int, depth: float) -> torch.Tensor:
    """RWKV-7's initial decay bias w0 (from the official `RWKV_Tmix_x070`): slow to fast across the channels, a zigzag
    within each head, slower in later layers (`depth` from 0 to 1)."""
    n = torch.arange(width, dtype=torch.float32)
    zigzag = ((n % head_dim) - (head_dim - 1) / 2) / ((head_dim - 1) / 2)
    zigzag = zigzag * zigzag.abs()
    return -6 + 6 * (n / (width - 1)) ** (1 + depth**0.3) + 0.5 + zigzag * 2.5


def log_decay(w: torch.Tensor) -> torch.Tensor:
    """RWKV-7's decay, log w = -exp(-0.5) sigmoid(.), written as the official code soft-clamps it, in (-0.607, 0)."""
    return -torch.exp(-F.softplus(-w.float()) - 0.5)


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


class LowRank(nn.Module):
    """`x A B`, with A at zero and B orthogonal at gain 0.1 (RWKV-7's initialisation of its low-rank maps)."""

    def __init__(self, width: int, rank: int, out: int | None = None) -> None:
        super().__init__()
        self.down = nn.Parameter(torch.zeros(width, rank))
        self.up = nn.Parameter(torch.zeros(rank, out or width))

    def reset_parameters(self) -> None:
        with torch.no_grad():
            self.down.zero_()
            nn.init.orthogonal_(self.up, gain=0.1)

    def forward(self, x: torch.Tensor, activation: Any = None) -> torch.Tensor:
        h = x @ self.down
        return (activation(h) if activation is not None else h) @ self.up


class RWKV7(nn.Module):
    """RWKV-7's time mix (arXiv 2503.14456, section 4, eqs. 1-22). Six token-shifted inputs x + (x_{t-1} - x) mu;
    r, k, v projections; a decay per channel w = exp(-exp(-0.5) sigmoid(w0 + tanh(x A) B)) and an in-context rate
    a = sigmoid(a0 + x A B); the removal key kk = normalize(k * k_k) per head and the replacement key
    k * (1 + (a - 1) k_a); the state S_t = S_{t-1} (diag(w_t) - kk_t^T (a_t * kk_t)) + v_t^T k_t read with r; a
    GroupNorm per head; a bonus (r * k * r_k) v per head; the gate sigmoid(x A) B; the value residual of the layers
    after the first (v + (v_first - v) sigmoid(v0 + x A B), the official code's form of the paper's lerp). State: the
    last input and S (heads x d x d). Initialisation as the official code (`RWKV_Tmix_x070` of RWKV-LM). Unlike
    RWKV-7, the block's norms are `MixerLayer`'s RMSNorms (RWKV-7: LayerNorms, and one more after the embedding)."""

    def __init__(self, config: MixerBodyConfig, index: int) -> None:
        super().__init__()
        d, self.head_dim = config.hidden_size, config.head_dim
        self.heads = d // self.head_dim
        self.kernel = config.rwkv7_kernel
        assert config.mixers is not None
        self.first = config.mixers.index('rwkv7') == index
        self.depth = index / max(1, len(config.mixers) - 1), 1 - index / len(config.mixers)
        self.mu = nn.Parameter(torch.zeros(6, d))  # r, w, k, v, a, g
        self.receptance = nn.Linear(d, d, bias=False)
        self.key = nn.Linear(d, d, bias=False)
        self.value = nn.Linear(d, d, bias=False)
        self.output = nn.Linear(d, d, bias=False)
        rank = config.lora_rank
        self.w0, self.w_lora = nn.Parameter(torch.zeros(d)), LowRank(d, rank)
        self.a0, self.a_lora = nn.Parameter(torch.zeros(d)), LowRank(d, rank)
        self.g_lora = LowRank(d, 2 * rank)
        if not self.first:
            self.v0, self.v_lora = nn.Parameter(torch.zeros(d)), LowRank(d, rank)
        self.k_k = nn.Parameter(torch.zeros(d))
        self.k_a = nn.Parameter(torch.zeros(d))
        self.r_k = nn.Parameter(torch.zeros(self.heads, self.head_dim))
        self.norm = nn.GroupNorm(self.heads, d, eps=64e-5)

    def reset_parameters(self) -> None:
        d = self.mu.shape[1]
        depth, remaining = self.depth
        n = torch.arange(d, dtype=torch.float32)
        ddd, linear = n / d, n / (d - 1) - 0.5
        zigzag = ((n % self.head_dim) - (self.head_dim - 1) / 2) / ((self.head_dim - 1) / 2)
        zigzag = zigzag * zigzag.abs()
        with torch.no_grad():
            for row, power in enumerate((0.2, 0.9, 0.7, 0.7, 0.9, 0.2)):
                self.mu[row] = 1.0 - ddd ** (power * remaining)
            self.w0.copy_(decay_init(d, self.head_dim, depth))
            self.a0.copy_(-0.19 + zigzag * 0.3 + linear * 0.4)
            if not self.first:
                self.v0.copy_(0.73 - linear * 0.4)
            self.k_k.copy_(0.71 - linear * 0.1)
            self.k_a.fill_(1.02)
            self.r_k.fill_(-0.04)
            self.receptance.weight.uniform_(-0.5 / d**0.5, 0.5 / d**0.5)
            self.key.weight.uniform_(-0.05 / d**0.5, 0.05 / d**0.5)
            self.value.weight.uniform_(-0.5 / d**0.5, 0.5 / d**0.5)
            self.output.weight.zero_()
            nn.init.ones_(self.norm.weight)
            nn.init.zeros_(self.norm.bias)

    def _inputs(self, x: torch.Tensor, previous: torch.Tensor, shared: Shared) -> tuple[torch.Tensor, ...]:
        """The recurrence's inputs and the gate from the layer input `x` and the previous position's `previous`."""
        xr, xw, xk, xv, xa, xg = (x + (previous - x) * mu for mu in self.mu)
        r, k, v = self.receptance(xr), self.key(xk), self.value(xv)
        log_w = log_decay(self.w0 + self.w_lora(xw, torch.tanh))
        if self.first:
            shared['v_first'] = v
        else:
            v = v + (shared['v_first'] - v) * torch.sigmoid(self.v0 + self.v_lora(xv))
        a = torch.sigmoid(self.a0 + self.a_lora(xa))
        g = self.g_lora(xg, torch.sigmoid)
        kk = merge(F.normalize(heads(k * self.k_k, self.head_dim), dim=-1))
        k = k * (1 + (a - 1) * self.k_a)
        return r, k, v, log_w, -kk, kk * a, g

    def _output(
        self, out: torch.Tensor, r: torch.Tensor, k: torch.Tensor, v: torch.Tensor, g: torch.Tensor
    ) -> torch.Tensor:
        out = self.norm(out.flatten(0, -2)).view_as(out).to(r.dtype)
        per_head = ((r * k).unflatten(-1, (self.heads, -1)) * self.r_k).sum(-1, keepdim=True)
        bonus = (per_head * v.unflatten(-1, (self.heads, -1))).flatten(-2)
        return self.output((out + bonus) * g)

    def initial_state(self, x: torch.Tensor) -> State:
        b, d = x.shape
        return (x.new_zeros(b, d), x.new_zeros(b, self.heads, self.head_dim, self.head_dim))

    def forward(self, x: torch.Tensor, shared: Shared) -> torch.Tensor:
        r, k, v, log_w, a, b, g = self._inputs(x, token_shift(x), shared)
        if self.kernel == 'fla' and x.is_cuda:
            out = fla_rwkv7(*(t.unflatten(-1, (-1, self.head_dim)) for t in (r, k, v, log_w, a, b))).flatten(-2)
        else:
            out = merge(dplr_chunked(*(heads(t, self.head_dim) for t in (r, k, v, log_w, a, b))))
        return self._output(out, r, k, v, g)

    def step(self, x: torch.Tensor, state: State, shared: Shared) -> tuple[torch.Tensor, State]:
        r, k, v, log_w, a, b, g = self._inputs(x, state[0], shared)
        out, s = dplr_step(state[1], *(heads(t, self.head_dim) for t in (r, k, v, log_w, a, b)))
        return self._output(merge(out), r, k, v, g), (x, s)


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
    the decode step reads it from buffers the caller fills (as staticlm's exported Transformer steps do). Not taken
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
        from staticlm.backend.onnx import _attend

        q, k, v = (heads(t, self.head_dim)[:, :, None] for t in self.qkv(x).chunk(3, dim=-1))
        new_bias = x.new_zeros(x.shape[0], 1, 1, 1)
        attended = _attend(q * self.head_dim**-0.5, k, v, state[0], state[1], shared['past_bias'], new_bias)[:, 0]
        recurrent, delta_state = self.delta.step_recur(x, state[2:])
        out = self.out_proj(self.norm(torch.cat([attended, recurrent], dim=-1)))
        return out, (k, v, *delta_state)


MIXERS: dict[str, type[nn.Module]] = {
    'conv': ShortConv,
    'mlstm': MLSTM,
    'rwkv7': RWKV7,
    'delta': GatedDelta,
    'hymba': ParallelHeads,
}


class SwiGLU(nn.Module):
    def __init__(self, config: MixerBodyConfig, index: int) -> None:
        super().__init__()
        d, width = config.hidden_size, config.intermediate_size
        self.gate_up = nn.Linear(d, 2 * width, bias=False)
        self.down = nn.Linear(width, d, bias=False)

    def initial_state(self, x: torch.Tensor) -> State:
        return ()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.gate_up(x).chunk(2, dim=-1)
        return self.down(F.silu(gate) * up)

    def step(self, x: torch.Tensor, state: State) -> tuple[torch.Tensor, State]:
        return self(x), ()


class ChannelMix(nn.Module):
    """RWKV-7's channel mix (arXiv 2503.14456, eqs. 23-24): relu(x' W_k)^2 W_v with x' = x + (x_{t-1} - x) mu.
    Initialisation as the official language model's `RWKV_CMix_x070` (RWKV-LM `RWKV-v7/train_temp/src/model.py`):
    mu = 1 - (i / d)^(remaining depth^4), W_k uniform in +-0.5 / sqrt(d), W_v 0. State: the last input."""

    def __init__(self, config: MixerBodyConfig, index: int) -> None:
        super().__init__()
        d, width = config.hidden_size, config.intermediate_size
        assert config.mixers is not None
        self.remaining = 1 - index / len(config.mixers)
        self.mu = nn.Parameter(torch.zeros(d))
        self.key = nn.Linear(d, width, bias=False)
        self.value = nn.Linear(width, d, bias=False)

    def reset_parameters(self) -> None:
        d = self.mu.shape[0]
        with torch.no_grad():
            self.mu.copy_(1.0 - (torch.arange(d, dtype=torch.float32) / d) ** (self.remaining**4))
            self.key.weight.uniform_(-0.5 / d**0.5, 0.5 / d**0.5)
            self.value.weight.zero_()

    def _mix(self, x: torch.Tensor, previous: torch.Tensor) -> torch.Tensor:
        return self.value(torch.relu(self.key(x + (previous - x) * self.mu)).square())

    def initial_state(self, x: torch.Tensor) -> State:
        return (x.new_zeros(x.shape),)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._mix(x, token_shift(x))

    def step(self, x: torch.Tensor, state: State) -> tuple[torch.Tensor, State]:
        return self._mix(x, state[0]), (x,)


FFNS: dict[str, type[nn.Module]] = {'swiglu': SwiGLU, 'rwkv': ChannelMix}

DEEP_EMBEDS = ('', 'static', 'learned')
"""The values of `MixerBodyConfig.deep_embed`."""

ID_BASE = 128
"""A token id rides beside the inputs as two columns, id // ID_BASE and id % ID_BASE: integers below 256, exact in
bfloat16, so the inputs keep the dtype the input layer gives them (vocabularies up to 32,768 tokens)."""


def encode_ids(input_ids: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """`(B, T)` token ids as `(B, T, 2)` columns of `dtype` (`ID_BASE`)."""
    return torch.stack([input_ids // ID_BASE, input_ids % ID_BASE], dim=-1).to(dtype)


def decode_ids(columns: torch.Tensor) -> torch.Tensor:
    """The inverse of `encode_ids`."""
    return (columns[..., 0].float() * ID_BASE + columns[..., 1].float()).round().long()


class DeepEmbed(nn.Module):
    """RWKV-8's DeepEmbed (BlinkDL, "RWKV-8 Heron preview (1)", 2025-05-26; `rwkv_v8_rc00_demo.py` of RWKV-LM): the
    feed-forward output of each layer scaled channelwise by a vector of the current token, `ffn(x) * (1 + e_t)`.

    `learned` is the published form: a learned row per token and layer (the published table starts at one; here
    e starts at zero, the same multiplier, so that weight decay pulls it towards one). `static` keeps the input a
    frozen table: e_t = x0_t A, a learned map of the body's input x0 (the frozen row through StaticLM's input map),
    A starting at zero, as RWKV-7a's DeepEmbed adds a map of the embedding to its learned rows."""

    def __init__(self, config: MixerBodyConfig, index: int) -> None:
        super().__init__()
        d = config.hidden_size
        self.learned = config.deep_embed == 'learned'
        self.weight = nn.Parameter(torch.zeros(config.deep_embed_vocab if self.learned else d, d))

    def reset_parameters(self) -> None:
        with torch.no_grad():
            self.weight.zero_()

    def forward(self, out: torch.Tensor, shared: Shared) -> torch.Tensor:
        """`out * (1 + e)` for the feed-forward output `out`, e from `shared`'s `ids` (`learned`) or `x0` (`static`).

        Written `out + out * e` in `out`'s dtype: the residual stream keeps the dtype it has without DeepEmbed (the
        learned table is float32 under bf16 autocast), and a small e is not rounded away in a bf16 `1 + e`."""
        e = F.embedding(shared['ids'], self.weight) if self.learned else shared['x0'] @ self.weight
        return out + out * e.to(out.dtype)


class MixerLayer(nn.Module):
    def __init__(self, config: MixerBodyConfig, index: int) -> None:
        super().__init__()
        assert config.mixers is not None
        d = config.hidden_size
        self.mixer_norm = nn.RMSNorm(d, eps=1e-5)
        self.mixer = cast(Mixer, MIXERS[config.mixers[index]](config, index))
        self.ffn_norm = nn.RMSNorm(d, eps=1e-5)
        self.ffn = cast(FeedForward, FFNS[config.ffn](config, index))
        self.deep_embed = DeepEmbed(config, index) if config.deep_embed else None

    def initial_state(self, x: torch.Tensor) -> State:
        return (*self.mixer.initial_state(x), *self.ffn.initial_state(x))

    def _scaled(self, out: torch.Tensor, shared: Shared) -> torch.Tensor:
        return out if self.deep_embed is None else self.deep_embed(out, shared)

    def forward(self, x: torch.Tensor, shared: Shared) -> torch.Tensor:
        x = x + self.mixer(self.mixer_norm(x), shared)
        return x + self._scaled(self.ffn(self.ffn_norm(x)), shared)

    def step(self, x: torch.Tensor, state: State, shared: Shared) -> tuple[torch.Tensor, State]:
        count = len(self.mixer.initial_state(x))
        out, mixer_state = self.mixer.step(self.mixer_norm(x), state[:count], shared)
        x = x + out
        out, ffn_state = self.ffn.step(self.ffn_norm(x), state[count:])
        return x + self._scaled(out, shared), (*mixer_state, *ffn_state)


INITIALIZED_BY_PAPER = (*MIXERS.values(), *FFNS.values(), LowRank, DeepEmbed)


class MixerBody(PreTrainedModel):
    """Pre-norm residual stack of `mixers` that maps `inputs_embeds` `(B, T, H)` to `last_hidden_state`."""

    config_class = MixerBodyConfig
    config: MixerBodyConfig

    def __init__(self, config: MixerBodyConfig) -> None:
        super().__init__(config)
        config.validate_architecture()
        if not config.mixers:
            raise ValueError('a mixer body needs mixers, one per layer')
        self.layers = nn.ModuleList(MixerLayer(config, index) for index in range(len(config.mixers)))
        self.norm = nn.RMSNorm(config.hidden_size, eps=1e-5)
        self.post_init()

    @classmethod
    def is_custom_code(cls) -> bool:
        # Otherwise transformers skips modules without parameters of their own (an mLSTM cell), whose
        # `reset_parameters` sets their children (see `position_bodies._InitializedAsTransformers`).
        return False

    def _init_weights(self, module: nn.Module) -> None:
        # Linear maps as Llama's (normal, std 0.02, biases 0). A module with an initialisation from its paper
        # defines `reset_parameters`; `apply` reaches a module after its children, so that one has the last word.
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, (nn.RMSNorm, HeadNorm)):
            nn.init.ones_(module.weight)
        elif (
            isinstance(module, nn.Conv1d)
            or isinstance(module, INITIALIZED_BY_PAPER)
            and hasattr(module, 'reset_parameters')
        ):
            cast(Any, module).reset_parameters()

    def set_input_embeddings(self, value: nn.Module | None) -> None:
        if value is not None:
            raise ValueError('the mixer body reads inputs_embeds only and holds no token table')

    def forward(
        self,
        inputs_embeds: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        cache: Any = None,
        use_cache: bool | None = None,
        **kwargs: Any,
    ) -> BaseModelOutputWithPast:
        """Hidden states of every position. `position_ids` are not read: the mixers carry the order.

        Raises:
            ValueError: With a cache, or with padding in `attention_mask`, which the mixers would read as tokens.
        """
        if cache is not None or use_cache:
            raise ValueError('the mixer body has no cache; score whole sequences or use MixerStep')
        if attention_mask is not None and not bool(attention_mask.all()):
            raise ValueError('the mixer body reads every position; padding is not supported')
        x, shared = self.read_inputs(inputs_embeds)
        for layer in self.layers:
            x = layer(x, shared)
        return BaseModelOutputWithPast(last_hidden_state=self.norm(x))

    def read_inputs(self, inputs: torch.Tensor) -> tuple[torch.Tensor, Shared]:
        """The residual stream's start and the values every layer reads (`DeepEmbed`'s) from the inputs: with
        `deep_embed='learned'`, the inputs carry the token ids in two more columns (`encode_ids`).

        Raises:
            ValueError: Inputs of another width than the body's (with the ids' columns): a learned DeepEmbed with an
                input that passes no ids, or ids with a body that reads none.
        """
        config, shared = self.config, cast(Shared, {})
        width = config.hidden_size + (2 if config.deep_embed == 'learned' else 0)
        if inputs.shape[-1] != width:
            raise ValueError(
                f'the body takes inputs {width} wide (deep_embed={config.deep_embed!r}), got {inputs.shape[-1]}: '
                "deep_embed='learned' needs an input that passes the token ids (staticlm_research.rwkv8's static_ids)"
            )
        x = inputs[..., : config.hidden_size]
        if config.deep_embed == 'learned':
            shared['ids'] = decode_ids(inputs[..., config.hidden_size :])
        if config.deep_embed == 'static':
            shared['x0'] = x
        return x, shared


class MixerStep(nn.Module):
    """One decode step of a `StaticLMForCausalLM` whose `text_config` is a `MixerBody`, for export.

    `forward(input_ids (B, 1), [past_bias (B, C),] *states)` returns the next-token scores `(B, V)` and the next
    states, each with the batch first; `initial_states(batch)` gives the states before the first token. A body with
    attention heads (`hymba`) also takes `past_bias`, 0 at the filled positions of its cache buffers (capacity C) and
    minus infinity elsewhere, and returns, for each state that `cache_flags` marks, the new position's keys or values
    `(B, heads, 1, d)`, which the caller writes into the buffer (`decode` does).
    """

    def __init__(self, model: StaticLMForCausalLM) -> None:
        super().__init__()
        body = model.model.text_model
        if not isinstance(body, MixerBody):
            raise TypeError(f'the model has no mixer body: {type(body).__name__}')
        self.model = model
        self.body = body
        self.layers = cast(list[MixerLayer], list(body.layers))
        x = torch.zeros(1, body.config.hidden_size)
        self.counts = [len(layer.initial_state(x)) for layer in self.layers]
        self.cache_flags = [
            position < getattr(layer.mixer, 'caches', 0)
            for layer, count in zip(self.layers, self.counts, strict=True)
            for position in range(count)
        ]
        self.has_cache = any(self.cache_flags)

    def initial_states(self, batch_size: int) -> list[torch.Tensor]:
        x = next(self.body.parameters()).new_zeros(batch_size, self.body.config.hidden_size)
        return [s for layer in self.layers for s in layer.initial_state(x)]

    def forward(self, input_ids: torch.Tensor, *inputs: torch.Tensor) -> tuple[torch.Tensor, ...]:
        stem = self.model.model
        x, shared = self.body.read_inputs(stem.input_embedding(input_ids, stem.input_table)[:, 0])
        states = inputs
        if self.has_cache:
            shared['past_bias'] = inputs[0][:, None, None]
            states = inputs[1:]
        new: list[torch.Tensor] = []
        start = 0
        for layer, count in zip(self.layers, self.counts, strict=True):
            x, state = layer.step(x, tuple(states[start : start + count]), shared)
            new += state
            start += count
        # Scored as (B, 1, H), as the whole-sequence model scores it (see RecurrentStep).
        logits = self.model.lm_head(self.body.norm(x)[:, None], self.model.output_table)[:, 0]
        return (logits, *new)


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
