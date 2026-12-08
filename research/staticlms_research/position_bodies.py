"""Bodies for `text_config` that differ from the grid's lfm2 body, or from the Llama body, only in their position
information (the position block of the scaling paper's ablations): `lfm2_norope` and `llama_norope` (the rotation
switched off: cos 1, sin 0), and `lfm2_sinusoidal` (no rotation, fixed sinusoids added to the inputs); and, for the
preliminary GPT-2 runs, `gpt2_nopos` (no positions) and `gpt2_sinusoidal` (fixed sinusoids in place of the learned
table). None of them has a trained position parameter, so `max_position_embeddings` (`n_positions` for GPT-2) bounds
only the input length that staticlms accepts. LFM2's short convolutions see the order of the last three tokens
whatever the variant.
"""

import math
from typing import Any

import torch
from torch import nn
from transformers import (
    GPT2Config,
    GPT2Model,
    Lfm2Config,
    Lfm2Model,
    LlamaConfig,
    LlamaModel,
    PreTrainedConfig,
    PreTrainedModel,
)
from transformers.cache_utils import Cache
from transformers.modeling_outputs import BaseModelOutputWithPast


class NoRotation(nn.Module):
    """A rotary embedding with every angle 0: queries and keys pass unrotated."""

    def __init__(self, head_dim: int) -> None:
        super().__init__()
        self.head_dim = head_dim

    def forward(self, x: torch.Tensor, position_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        shape = (*position_ids.shape, self.head_dim)
        return x.new_ones(shape), x.new_zeros(shape)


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


class ZeroPositions(nn.Module):
    """GPT-2's position table replaced by zeros: no parameter, so nothing to train or decay."""

    def forward(self, position_ids: torch.Tensor) -> torch.Tensor:
        return position_ids.new_zeros((), dtype=torch.float32)


class _InitializedAsTransformers:
    """Initialize as the transformers class does: transformers counts a class defined outside `transformers.` as
    custom code and then skips the initialization of modules without parameters of their own (GPT2Attention, GPT2MLP,
    whose `c_proj` GPT-2 scales to std 0.02 / sqrt(2 * n_layer))."""

    @classmethod
    def is_custom_code(cls) -> bool:
        return False


def _head_dim(config: PreTrainedConfig) -> int:
    return getattr(config, 'head_dim', None) or config.hidden_size // config.num_attention_heads


class LlamaNoRopeConfig(LlamaConfig):
    model_type = 'llama_norope'


class LlamaNoRopeModel(_InitializedAsTransformers, LlamaModel):
    config_class = LlamaNoRopeConfig

    def __init__(self, config: LlamaConfig) -> None:
        super().__init__(config)
        self.rotary_emb = NoRotation(_head_dim(config))  # type: ignore[assignment]


class Lfm2NoRopeConfig(Lfm2Config):
    model_type = 'lfm2_norope'


class Lfm2NoRopeModel(_InitializedAsTransformers, Lfm2Model):
    config_class = Lfm2NoRopeConfig

    def __init__(self, config: Lfm2Config) -> None:
        super().__init__(config)
        self.rotary_emb = NoRotation(_head_dim(config))  # type: ignore[assignment]


class Lfm2SinusoidalConfig(Lfm2Config):
    model_type = 'lfm2_sinusoidal'


class Lfm2SinusoidalModel(_InitializedAsTransformers, Lfm2Model):
    config_class = Lfm2SinusoidalConfig

    def __init__(self, config: Lfm2Config) -> None:
        super().__init__(config)
        self.rotary_emb = NoRotation(_head_dim(config))  # type: ignore[assignment]
        self.positions = SinusoidalPositions(config.max_position_embeddings, config.hidden_size)

    def forward(  # type: ignore[override]
        self,
        input_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        cache: Cache | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> BaseModelOutputWithPast:
        """`Lfm2Model.forward` on `inputs_embeds` plus the sinusoids of their positions (staticlms passes no ids)."""
        assert inputs_embeds is not None and input_ids is None
        if position_ids is None:
            past = cache.get_seq_length() if cache is not None else 0
            position_ids = (torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device) + past)[None]
        inputs_embeds = inputs_embeds + self.positions(position_ids).to(inputs_embeds.dtype)
        output: BaseModelOutputWithPast = super().forward(
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            **kwargs,
        )
        return output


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


POSITION_BODIES: tuple[tuple[type[PreTrainedConfig], type[PreTrainedModel]], ...] = (
    (GPT2NoPosConfig, GPT2NoPosModel),
    (GPT2SinusoidalConfig, GPT2SinusoidalModel),
    (LlamaNoRopeConfig, LlamaNoRopeModel),
    (Lfm2NoRopeConfig, Lfm2NoRopeModel),
    (Lfm2SinusoidalConfig, Lfm2SinusoidalModel),
)
