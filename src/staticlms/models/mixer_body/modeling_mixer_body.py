"""Recurrent RWKV-7 backbone (`mixer_body`) for `StaticLMForCausalLM` (`{"model_type": "mixer_body",
"mixers": ["rwkv7", ...], "ffn": "rwkv", ...}`).

Builds a pre-norm residual stack (`x + mixer(norm(x))`, `x + ffn(norm(x))`, and a final RMSNorm) whose fixed-size
recurrent state gives constant-cost single-token decoding at any sequence position. Provides both `forward` over full
blocks (with `dplr_chunked` in pure PyTorch, or `fla_rwkv7` on CUDA when `rwkv7_kernel='fla'`) and `step` for single-
token recurrent updates (`MixerStep` / `MixerCache`).
"""

from collections.abc import Callable
from typing import Any, ClassVar, Protocol, cast

import torch
import torch.nn.functional as F
from huggingface_hub.dataclasses import strict
from torch import nn
from transformers import PreTrainedConfig, PreTrainedModel
from transformers.modeling_outputs import BaseModelOutputWithPast

from staticlms.models.static_lm import StaticLMForCausalLM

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
"""Positions per chunk of `dplr_chunked`. With a log decay of at least -exp(-0.5) per position (RWKV-7's range),
the decay inverted within a chunk stays below exp(16 x 0.61) = 1.6e4, safe in float32."""


@strict
class MixerBodyConfig(PreTrainedConfig):
    """Configuration class for `MixerBody`.

    Attributes:
        mixers: Sequence mixer name per layer (keys in `MIXERS`, such as `'rwkv7'`).
        hidden_size: Residual stream width.
        intermediate_size: Feed-forward hidden dimension per layer.
        ffn: Feed-forward block type: `'swiglu'` or `'rwkv'` (token-shifted squared-ReLU channel mix).
        head_dim: Per-head dimension of matrix-state mixers (must divide `hidden_size`).
        conv_kernel: Kernel width for short-convolution mixers (research mixers only).
        lora_rank: Low-rank projection width for RWKV-7 decay, in-context rate, and value residual (gate uses twice
            this rank).
        max_position_embeddings: Maximum sequence length accepted (also sets default `block_size` in `staticlms train`).
        rwkv7_kernel: Recurrence kernel for `rwkv7` over full blocks on CUDA: `'dplr_chunked'` (pure PyTorch float32)
            or `'fla'` (`fla.ops.rwkv7.chunk_rwkv7` Triton kernel in input dtype, requiring `fla-core`). CPU execution
            and single-token decoding use pure PyTorch in both modes, so a model trained with `fla` scores on a CPU
            within the kernels' rounding of its CUDA scores.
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

    @property
    def num_hidden_layers(self) -> int:
        return len(self.mixers or ())

    def validate_architecture(self) -> None:
        # None is the default a bare config takes (staticlms builds one to read the defaults); a body needs mixers.
        unknown = sorted(set(self.mixers or ()) - set(MIXERS))
        if self.mixers == [] or unknown:
            research = set(unknown) <= set(RESEARCH_MIXERS) if unknown else False
            hint = (
                f". {', '.join(unknown)}: a research mixer, which the repository's research package adds: import "
                'staticlms_research before loading'
                if research
                else ''
            )
            raise ValueError(f'mixers must name mixers of {sorted(MIXERS)}, got {self.mixers}{hint}')
        if self.ffn not in FFNS:
            raise ValueError(f'ffn must be one of {sorted(FFNS)}, got {self.ffn!r}')
        if self.rwkv7_kernel not in RWKV7_KERNELS:
            raise ValueError(f'rwkv7_kernel must be one of {sorted(RWKV7_KERNELS)}, got {self.rwkv7_kernel!r}')
        for name in ('hidden_size', 'intermediate_size', 'conv_kernel', 'lora_rank'):
            if getattr(self, name) < 1:
                raise ValueError(f'{name} must be positive, got {getattr(self, name)}')
        if self.head_dim < 2:
            raise ValueError(f'head_dim must be at least 2, got {self.head_dim}')
        if self.hidden_size % self.head_dim:
            raise ValueError(f'hidden_size {self.hidden_size} is not a multiple of head_dim {self.head_dim}')


def token_shift(x: torch.Tensor) -> torch.Tensor:
    """`x` `(B, T, H)` moved one position later, zeros at the first position."""
    return F.pad(x, (0, 0, 1, -1))


def shifted(x: torch.Tensor, previous: torch.Tensor) -> torch.Tensor:
    """`x` `(B, T, H)` moved one position later, `previous` `(B, H)` at the first position."""
    return torch.cat([previous[:, None], x[:, :-1]], dim=1)


# The delta-rule recurrence of `rwkv7` (and of the research mixer `delta`), per head, with the state S (d_v x d_k):
#     S_t = S_{t-1} (diag(w_t) + a_t b_t^T) + v_t k_t^T,    o_t = S_t q_t
# (RWKV-7, arXiv 2503.14456, eq. 17; the gated delta rule of arXiv 2412.06464 and 2510.26692 is the case
# a_t = -w_t * k_t, b_t = beta_t k_t). All tensors are (B, heads, T, d); `log_w` is log w_t.


def dplr_step(state: torch.Tensor, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, log_w: torch.Tensor,
              a: torch.Tensor, b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:  # fmt: skip
    """One position: `state` `(B, heads, d_v, d_k)`, the rest `(B, heads, d)`; returns o_t and S_t."""
    dtype = torch.promote_types(q.dtype, torch.float32)
    with torch.autocast(q.device.type, enabled=False):
        state = state.to(dtype)
        q, k, v, log_w, a, b = (t.to(dtype) for t in (q, k, v, log_w, a, b))
        # Products with the state as MatMul: one graph node each in the exported step.
        sa = state @ a[..., None]
        state = state * log_w.exp()[..., None, :] + sa * b[..., None, :] + v[..., :, None] * k[..., None, :]
        return (state @ q[..., None])[..., 0], state


def dplr_chunked(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, log_w: torch.Tensor, a: torch.Tensor,
                 b: torch.Tensor) -> torch.Tensor:  # fmt: skip
    """The outputs o_t of a whole sequence from S_0 = 0, in chunks of `CHUNK` positions (float32)."""
    return dplr_chunked_from(None, q, k, v, log_w, a, b)[0]


def dplr_chunked_from(
    state: torch.Tensor | None,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    log_w: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    use_triangular_solve: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The outputs o_t of a sequence from the state `state` `(B, heads, d_v, d_k)` (`None` for S_0 = 0), in chunks
    of `CHUNK` positions, and the state after its last position (both float32). The positions that pad the length
    to whole chunks have a decay of 1 and no input, so they leave the state as it is.

    Within a chunk, with G_t the cumulative log decay from the chunk's start, the unknowns x_t = S_{t-1} a_t solve a
    unit lower-triangular system (the WY form of the delta rule): x = (I - L)^-1 (A S_0^T + M v), L_ts = <a~_t, b~_s>
    and M_ts = <a~_t, k~_s> for s < t, where a~ = a e^{G_{t-1}}, b~ = b e^{-G_s}, k~ = k e^{-G_s}. When
    `use_triangular_solve=False`, `(I - L)^-1` is computed via `(I + L)(I + L^2)(I + L^4)...` for ONNX export. The
    outputs and the chunk's last state follow from x by matrix products. Only the carry of S from chunk to chunk is a
    loop.
    """
    batch, heads_count, length, _ = q.shape
    pad = -length % CHUNK
    dtype = torch.promote_types(q.dtype, torch.float32)
    with torch.autocast(q.device.type, enabled=False):
        state = (
            q.new_zeros(batch, heads_count, v.shape[-1], k.shape[-1], dtype=dtype)
            if state is None
            else state.to(dtype)
        )
        if length == 0:
            return q.new_zeros(batch, heads_count, 0, v.shape[-1], dtype=dtype), state
        inputs = (t.to(dtype) for t in (q, k, v, log_w, a, b))
        if pad:
            inputs = (F.pad(t, (0, 0, 0, pad)) for t in inputs)
        n = (length + pad) // CHUNK
        q, k, v, log_w, a, b = (t.unflatten(2, (n, CHUNK)) for t in inputs)
        g = log_w.cumsum(-2)
        g_last = g[..., -1:, :]
        a_t, q_t = a * (g - log_w).exp(), q * g.exp()
        b_t, k_t = b * (-g).exp(), k * (-g).exp()
        strict_lower = torch.ones(CHUNK, CHUNK, dtype=torch.bool, device=q.device).tril(-1)
        lower = torch.ones(CHUNK, CHUNK, dtype=torch.bool, device=q.device).tril()
        eye = torch.eye(CHUNK, dtype=dtype, device=q.device)
        ab = (a_t @ b_t.transpose(-1, -2)).masked_fill(~strict_lower, 0)
        if use_triangular_solve:
            solve = torch.linalg.solve_triangular(eye - ab, eye.expand_as(ab).contiguous(), upper=False)
        else:
            assert CHUNK & (CHUNK - 1) == 0, 'the product form of the inverse needs a power of two'
            power = ab
            solve = eye + power
            for _ in range(CHUNK.bit_length() - 2):
                power = power @ power
                solve = solve @ (eye + power)
        x_v = solve @ ((a_t @ k_t.transpose(-1, -2)).masked_fill(~strict_lower, 0) @ v)
        x_s = solve @ a_t  # x = x_v + x_s S_0^T
        qb = (q_t @ b_t.transpose(-1, -2)).masked_fill(~lower, 0)
        qk = (q_t @ k_t.transpose(-1, -2)).masked_fill(~lower, 0)
        b_end, k_end = b * (g_last - g).exp(), k * (g_last - g).exp()
        outputs = []
        for i in range(n):
            x = x_v[:, :, i] + x_s[:, :, i] @ state.transpose(-1, -2)
            outputs.append(q_t[:, :, i] @ state.transpose(-1, -2) + qb[:, :, i] @ x + qk[:, :, i] @ v[:, :, i])
            state = (
                state * g_last[:, :, i].exp()
                + x.transpose(-1, -2) @ b_end[:, :, i]
                + v[:, :, i].transpose(-1, -2) @ k_end[:, :, i]
            )
        out = torch.stack(outputs, 2).flatten(2, 3)
        return (out[:, :, :length] if pad else out), state


Recurrence = Callable[..., tuple[torch.Tensor, torch.Tensor]]
"""`dplr_chunked_from`'s signature: the outputs over a block from a state, and the state after it."""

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
            "staticlms extra 'fla'), on a machine with CUDA and Triton"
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


def _channel_zigzag(width: int, head_dim: int) -> torch.Tensor:
    n = torch.arange(width, dtype=torch.float32)
    zigzag = ((n % head_dim) - (head_dim - 1) / 2) / ((head_dim - 1) / 2)
    return zigzag * zigzag.abs()


def decay_init(width: int, head_dim: int, depth: float) -> torch.Tensor:
    """RWKV-7's initial decay bias w0 (from the official `RWKV_Tmix_x070`): slow to fast across the channels, a zigzag
    within each head, slower in later layers (`depth` from 0 to 1)."""
    n = torch.arange(width, dtype=torch.float32)
    return -6 + 6 * (n / (width - 1)) ** (1 + depth**0.3) + 0.5 + _channel_zigzag(width, head_dim) * 2.5


def log_decay(w: torch.Tensor) -> torch.Tensor:
    """RWKV-7's decay, log w = -exp(-0.5) sigmoid(.), written as the official code soft-clamps it, in (-0.607, 0)."""
    dtype = torch.promote_types(w.dtype, torch.float32)
    return -torch.exp(-F.softplus(-w.to(dtype)) - 0.5)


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
        zigzag = _channel_zigzag(d, self.head_dim)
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
        gn_dtype = torch.promote_types(r.dtype, torch.float32)
        out = (
            F.group_norm(
                out.flatten(0, -2).to(gn_dtype),
                self.heads,
                self.norm.weight.to(gn_dtype),
                self.norm.bias.to(gn_dtype),
                self.norm.eps,
            )
            .view_as(out)
            .to(r.dtype)
        )
        per_head = ((r * k).unflatten(-1, (self.heads, -1)) * self.r_k).sum(-1, keepdim=True)
        bonus = (per_head * v.unflatten(-1, (self.heads, -1))).flatten(-2)
        return self.output((out + bonus) * g)

    def initial_state(self, x: torch.Tensor) -> State:
        b, d = x.shape
        s_dtype = torch.promote_types(x.dtype, torch.float32)
        return (x.new_zeros(b, d), x.new_zeros(b, self.heads, self.head_dim, self.head_dim, dtype=s_dtype))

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

    def scan(
        self, x: torch.Tensor, state: State, shared: Shared, recurrence: Recurrence = dplr_chunked_from
    ) -> tuple[torch.Tensor, State]:
        """`forward` over a block `x` `(B, T, H)` that continues from `state`, and the state after it; `recurrence`
        computes the recurrence over the block from the state (the ONNX export passes a form without a solve)."""
        r, k, v, log_w, a, b, g = self._inputs(x, shifted(x, state[0]), shared)
        out, s = recurrence(state[1], *(heads(t, self.head_dim) for t in (r, k, v, log_w, a, b)))
        return self._output(merge(out), r, k, v, g), (x[:, -1], s)


MIXERS: dict[str, type[nn.Module]] = {'rwkv7': RWKV7}
"""The mixers a config can name, by name. `import staticlms_research` adds `RESEARCH_MIXERS`."""
RESEARCH_MIXERS = ('conv', 'mlstm', 'delta', 'hymba')
"""The mixers of the repository's research package, named in the error for a config that needs it."""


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

    def scan(self, x: torch.Tensor, state: State) -> tuple[torch.Tensor, State]:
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

    def scan(self, x: torch.Tensor, state: State) -> tuple[torch.Tensor, State]:
        return self._mix(x, shifted(x, state[0])), (x[:, -1],)


FFNS: dict[str, type[nn.Module]] = {'swiglu': SwiGLU, 'rwkv': ChannelMix}


class MixerLayer(nn.Module):
    def __init__(self, config: MixerBodyConfig, index: int) -> None:
        super().__init__()
        assert config.mixers is not None
        d = config.hidden_size
        self.mixer_norm = nn.RMSNorm(d, eps=1e-5)
        self.mixer = cast(Mixer, MIXERS[config.mixers[index]](config, index))
        self.ffn_norm = nn.RMSNorm(d, eps=1e-5)
        self.ffn = cast(FeedForward, FFNS[config.ffn](config, index))

    def initial_state(self, x: torch.Tensor) -> State:
        return (*self.mixer.initial_state(x), *self.ffn.initial_state(x))

    def forward(self, x: torch.Tensor, shared: Shared) -> torch.Tensor:
        x = x + self.mixer(self.mixer_norm(x), shared)
        return x + self.ffn(self.ffn_norm(x))

    def step(self, x: torch.Tensor, state: State, shared: Shared) -> tuple[torch.Tensor, State]:
        count = len(self.mixer.initial_state(x))
        out, mixer_state = self.mixer.step(self.mixer_norm(x), state[:count], shared)
        x = x + out
        out, ffn_state = self.ffn.step(self.ffn_norm(x), state[count:])
        return x + out, (*mixer_state, *ffn_state)

    def scan(
        self, x: torch.Tensor, state: State, shared: Shared, recurrence: Recurrence = dplr_chunked_from
    ) -> tuple[torch.Tensor, State]:
        """`forward` over a block `x` `(B, T, H)` that continues from `state`, and the state after it; the
        `rwkv7` mixer only (`RWKV7.scan`)."""
        mixer, ffn = cast(RWKV7, self.mixer), cast(SwiGLU | ChannelMix, self.ffn)
        count = len(mixer.initial_state(x[:, 0]))
        out, mixer_state = mixer.scan(self.mixer_norm(x), state[:count], shared, recurrence)
        x = x + out
        out, ffn_state = ffn.scan(self.ffn_norm(x), state[count:])
        return x + out, (*mixer_state, *ffn_state)


class MixerCache:
    """Recurrent state cache for `MixerBody`: stores per-layer token-shift inputs and time-mix matrix states.

    Pass as `cache` with `use_cache=True` to advance the state in place across calls (the output does not return it);
    `get_seq_length()` returns total tokens processed so far.
    """

    def __init__(self) -> None:
        self.states: list[State] | None = None
        self.length = 0

    def get_seq_length(self, layer_idx: int = 0) -> int:
        return self.length


NORMS: list[type[nn.Module]] = [nn.RMSNorm]
"""Norms whose weight `MixerBody` sets to one. `import staticlms_research` adds the research mixers' norm."""


class MixerBody(PreTrainedModel):
    """Pre-norm residual stack of `mixers` that maps `inputs_embeds` `(B, T, H)` to `last_hidden_state`."""

    config_class = MixerBodyConfig
    config: MixerBodyConfig
    layer_kinds_attr: ClassVar[str] = 'mixers'

    def __init__(self, config: MixerBodyConfig) -> None:
        super().__init__(config)
        config.validate_architecture()
        if not config.mixers:
            raise ValueError('a mixer body needs mixers, one per layer')
        self.layers = nn.ModuleList(MixerLayer(config, index) for index in range(len(config.mixers)))
        self.norm = nn.RMSNorm(config.hidden_size, eps=1e-5)
        self.post_init()

    def make_cache(self) -> MixerCache | None:
        if all(isinstance(cast(MixerLayer, layer).mixer, RWKV7) for layer in self.layers):
            return MixerCache()
        return None

    @classmethod
    def _can_set_attn_implementation(cls) -> bool:
        return False

    @classmethod
    def is_custom_code(cls) -> bool:
        # Otherwise transformers skips modules without parameters of their own (a research mixer's cell), whose
        # `reset_parameters` sets their children.
        return False

    def _init_weights(self, module: nn.Module) -> None:
        # Linear maps as Llama's (normal, std 0.02, biases 0). A module with an initialisation from its paper
        # defines `reset_parameters`; `apply` reaches a module after its children, so that one has the last word.
        # The registries are read here, not at import, so that the research mixers added later are reached too.
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, tuple(NORMS)):
            nn.init.ones_(cast(Any, module).weight)
        elif (
            isinstance(module, nn.Conv1d)
            or isinstance(module, (*MIXERS.values(), *FFNS.values(), LowRank))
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

        With a `MixerCache`, the positions continue from the state it holds, and it holds the state after them: one
        token goes through each layer's step, as `MixerStep` computes it, a longer input through the chunked
        recurrence from that state.

        Raises:
            ValueError: With a cache that is not a `MixerCache` (transformers' `generate` builds one), with
                `use_cache` and no cache or a `MixerCache` and `use_cache=False`, with a cache and a research mixer,
                or with padding in `attention_mask`, which the mixers would read as tokens.
        """
        if cache is not None and isinstance(cache, MixerCache) and use_cache is False:
            raise ValueError('a MixerCache is read and advanced only with use_cache=True')
        if (cache is None and use_cache) or (cache is not None and not isinstance(cache, MixerCache)):
            raise ValueError(
                'the mixer body keeps its state in a MixerCache, which model.generate does not build: generate with '
                "staticlms.StaticLMGenerator (backend 'torch'), or with model.generate(..., use_cache=False), which "
                'reads the whole sequence again for every new token'
            )
        if attention_mask is not None and not bool(attention_mask.all()):
            raise ValueError('the mixer body reads every position; padding is not supported')
        x, shared = inputs_embeds, cast(Shared, {})
        if cache is None:
            if x.shape[1] == 0:
                return BaseModelOutputWithPast(last_hidden_state=self.norm(x))
            for layer in self.layers:
                x = layer(x, shared)
            return BaseModelOutputWithPast(last_hidden_state=self.norm(x))
        layers = cast(list[MixerLayer], list(self.layers))
        if any(not isinstance(layer.mixer, RWKV7) for layer in layers):
            raise ValueError(f'a MixerCache carries the state of rwkv7 mixers only, not of {self.config.mixers}')
        if x.shape[1] == 0:
            return BaseModelOutputWithPast(last_hidden_state=self.norm(x))
        states = cache.states or [layer.initial_state(x[:, 0]) for layer in layers]
        new = []
        for layer, state in zip(layers, states, strict=True):
            if x.shape[1] == 1:
                out, state = layer.step(x[:, 0], state, shared)
                x = out[:, None]
            else:
                x, state = layer.scan(x, state, shared)
            new.append(state)
        cache.states = new
        cache.length += inputs_embeds.shape[1]
        return BaseModelOutputWithPast(last_hidden_state=self.norm(x))


class MixerStep(nn.Module):
    """One decode step of a `StaticLMForCausalLM` whose `text_config` is a `MixerBody`, for export.

    `forward(input_ids (B, 1), [past_bias (B, C),] *states)` returns the next-token scores `(B, V)` and the next
    states, each with the batch first; `initial_states(batch)` gives the states before the first token. A body with
    attention heads (the research mixer `hymba`) also takes `past_bias`, 0 at the filled positions of its cache
    buffers (capacity C) and minus infinity elsewhere, and returns, for each state that `cache_flags` marks, the new
    position's keys or values `(B, heads, 1, d)`, which the caller writes into the buffer.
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
        x = stem.input_embedding(input_ids, stem.input_table)[:, 0]
        shared: Shared = {}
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
        # Scored as (B, 1, H), as the whole-sequence model scores it.
        logits = self.model.lm_head(self.body.norm(x)[:, None], self.model.output_table)[:, 0]
        return (logits, *new)
