"""Causal sequence models that turn per-position inputs `(B, T, H)` into hidden states `(B, T, H)`.

The Transformer block is written out here instead of using `nn.TransformerEncoderLayer` or a transformers
model so that its parameters map one to one onto the preliminary prototype's (`qkv`, `out`, `norm1`, ...).
That mapping is what lets `research/tools/check_prelim_parity.py` load prototype weights and match its logits
within 1e-5. `nn.TransformerEncoderLayer` splits the projections differently and switches to a fused kernel
in eval mode, which would change both the state dict keys and the numerics.
"""

from collections.abc import Callable
from enum import StrEnum
from functools import partial

import torch
import torch.nn.functional as F
from torch import nn
from transformers.modeling_layers import GradientCheckpointingLayer


class Backbone(StrEnum):
    """Names of the registered backbones."""

    TRANSFORMER = 'transformer'
    GRU = 'gru'
    LSTM = 'lstm'


class CausalSelfAttention(nn.Module):
    def __init__(self, hidden_size: int, num_attention_heads: int) -> None:
        super().__init__()
        if hidden_size % num_attention_heads:
            raise ValueError(
                f'hidden_size ({hidden_size}) must be divisible by num_attention_heads ({num_attention_heads})'
            )
        self.head_dim = hidden_size // num_attention_heads
        self.qkv = nn.Linear(hidden_size, 3 * hidden_size)
        self.out = nn.Linear(hidden_size, hidden_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # The head count comes from the qkv output, not from the input width: DeepSpeed AutoTP gives each rank the
        # q, k and v rows of whole heads, so a rank's qkv output holds only its own heads.
        B, T, _ = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, -1, self.head_dim).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.out(y.transpose(1, 2).reshape(B, T, -1))


class TransformerLayer(GradientCheckpointingLayer):
    """Pre-LayerNorm block: causal attention, then a 4x GELU MLP.

    `GradientCheckpointingLayer` lets `activation_checkpointing` recompute the block in the backward pass. It adds
    no parameters, so the state dict is unchanged.
    """

    def __init__(self, hidden_size: int, num_attention_heads: int) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_size)
        self.attn = CausalSelfAttention(hidden_size, num_attention_heads)
        self.norm2 = nn.LayerNorm(hidden_size)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_size, 4 * hidden_size), nn.GELU(), nn.Linear(4 * hidden_size, hidden_size)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))


class TransformerBackbone(nn.Module):
    """Causal Transformer. With zero layers it is only a final LayerNorm."""

    def __init__(
        self, hidden_size: int, num_hidden_layers: int, num_attention_heads: int, max_position_embeddings: int
    ) -> None:
        super().__init__()
        # With no attention layer, the decoder's offset embedding already carries the position.
        self.position_embedding = nn.Embedding(max_position_embeddings, hidden_size) if num_hidden_layers else None
        self.layers = nn.ModuleList(
            TransformerLayer(hidden_size, num_attention_heads) for _ in range(num_hidden_layers)
        )
        self.norm = nn.LayerNorm(hidden_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.position_embedding is not None:
            x = x + self.position_embedding.weight[: x.shape[1]]
        for layer in self.layers:
            x = layer(x)
        return self.norm(x)


class RecurrentBackbone(nn.Module):
    """Unidirectional GRU or LSTM followed by a LayerNorm."""

    def __init__(
        self,
        hidden_size: int,
        num_hidden_layers: int,
        num_attention_heads: int,
        max_position_embeddings: int,
        cell: type[nn.GRU | nn.LSTM],
    ) -> None:
        super().__init__()
        if num_hidden_layers < 1:
            raise ValueError(f'{cell.__name__} backbone needs num_hidden_layers >= 1, got {num_hidden_layers}')
        self.rnn = cell(hidden_size, hidden_size, num_layers=num_hidden_layers, batch_first=True)
        self.norm = nn.LayerNorm(hidden_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # cuDNN has no bfloat16 RNN kernels under float32-weight autocast, so cast to the RNN weights' dtype.
        with torch.autocast(x.device.type, enabled=False):
            return self.norm(self.rnn(x.to(next(self.rnn.parameters()).dtype))[0])


BackboneFactory = Callable[[int, int, int, int], nn.Module]

BACKBONES: dict[Backbone, BackboneFactory] = {
    Backbone.TRANSFORMER: TransformerBackbone,
    Backbone.GRU: partial(RecurrentBackbone, cell=nn.GRU),
    Backbone.LSTM: partial(RecurrentBackbone, cell=nn.LSTM),
}


def build_backbone(
    name: str, hidden_size: int, num_hidden_layers: int, num_attention_heads: int, max_position_embeddings: int
) -> nn.Module:
    """Instantiate a registered backbone.

    Args:
        name: A `Backbone` value.
        hidden_size: Width `H` of the decoder.
        num_hidden_layers: Number of layers. Zero is allowed only for `transformer`.
        num_attention_heads: Attention heads (ignored by recurrent backbones).
        max_position_embeddings: Longest sequence the backbone must accept.

    Returns:
        The backbone module.
    """
    return BACKBONES[Backbone(name)](hidden_size, num_hidden_layers, num_attention_heads, max_position_embeddings)
