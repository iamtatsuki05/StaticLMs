"""Transformer bodies for `text_config` that differ from GPT-2 or Llama only in their position information (a research
prototype): `gpt2_nopos` (no positions), `gpt2_sinusoidal` (fixed sinusoids added to the inputs) and `llama_norope`
(the rotation switched off: cos 1, sin 0). None of them has a trained position parameter, so `max_position_embeddings`
bounds only the input length that staticlm accepts (`n_positions` for the GPT-2 ones).
"""

import math

import torch
from torch import nn
from transformers import GPT2Config, GPT2Model, LlamaConfig, LlamaModel, PreTrainedConfig, PreTrainedModel


class ZeroPositions(nn.Module):
    """GPT-2's position table replaced by zeros: no parameter, so nothing to train or decay."""

    def forward(self, position_ids: torch.Tensor) -> torch.Tensor:
        return position_ids.new_zeros((), dtype=torch.float32)


class SinusoidalPositions(nn.Module):
    """The fixed sinusoids of "Attention Is All You Need", unscaled: `sin` in even and `cos` in odd dimensions."""

    def __init__(self, max_positions: int, hidden_size: int) -> None:
        super().__init__()
        position = torch.arange(max_positions, dtype=torch.float32)[:, None]
        frequency = torch.exp(
            torch.arange(0, hidden_size, 2, dtype=torch.float32) * (-math.log(10000.0) / hidden_size)
        )
        table = torch.zeros(max_positions, hidden_size)
        table[:, 0::2] = torch.sin(position * frequency)
        table[:, 1::2] = torch.cos(position * frequency)
        # Persistent: from_pretrained builds modules on the meta device and fills only what the checkpoint holds.
        self.table: torch.Tensor
        self.register_buffer('table', table)

    def forward(self, position_ids: torch.Tensor) -> torch.Tensor:
        return self.table[position_ids]


class _InitializedAsTransformers:
    """Initialize as the transformers class does. transformers counts a class defined outside `transformers.` as
    custom code and then skips modules without parameters of their own (GPT2Attention, GPT2MLP), whose `c_proj` GPT-2
    scales to std 0.02 / sqrt(2 * n_layer); these subclasses would start with std 0.02 there instead."""

    @classmethod
    def is_custom_code(cls) -> bool:
        return False


class GPT2NoPosConfig(GPT2Config):
    model_type = 'gpt2_nopos'


class GPT2NoPosModel(_InitializedAsTransformers, GPT2Model):
    config_class = GPT2NoPosConfig

    def __init__(self, config: GPT2Config) -> None:
        super().__init__(config)
        self.wpe = ZeroPositions()  # type: ignore[assignment]


class GPT2SinusoidalConfig(GPT2Config):
    model_type = 'gpt2_sinusoidal'


class GPT2SinusoidalModel(_InitializedAsTransformers, GPT2Model):
    config_class = GPT2SinusoidalConfig

    def __init__(self, config: GPT2Config) -> None:
        super().__init__(config)
        self.wpe = SinusoidalPositions(config.n_positions, config.n_embd)  # type: ignore[assignment]


class NoRotation(nn.Module):
    """Llama's rotary embedding with every angle 0: queries and keys pass unrotated."""

    def __init__(self, head_dim: int) -> None:
        super().__init__()
        self.head_dim = head_dim

    def forward(self, x: torch.Tensor, position_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        shape = (*position_ids.shape, self.head_dim)
        return x.new_ones(shape), x.new_zeros(shape)


class LlamaNoRopeConfig(LlamaConfig):
    model_type = 'llama_norope'


class LlamaNoRopeModel(_InitializedAsTransformers, LlamaModel):
    config_class = LlamaNoRopeConfig

    def __init__(self, config: LlamaConfig) -> None:
        super().__init__(config)
        head_dim = getattr(config, 'head_dim', None) or config.hidden_size // config.num_attention_heads
        self.rotary_emb = NoRotation(head_dim)  # type: ignore[assignment]


POSITION_BODIES: tuple[tuple[type[PreTrainedConfig], type[PreTrainedModel]], ...] = (
    (GPT2NoPosConfig, GPT2NoPosModel),
    (GPT2SinusoidalConfig, GPT2SinusoidalModel),
    (LlamaNoRopeConfig, LlamaNoRopeModel),
)
