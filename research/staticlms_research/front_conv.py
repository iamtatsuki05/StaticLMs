"""The Llama body with one residual depthwise causal convolution on its inputs, `x + conv(x)`, before the first layer
(the probe of `p1-arch-exploration-2.md`: does a frozen, context-free input gain from mixing neighbouring tokens
before anything else, as the convolution-first `lfm2` body suggests?). `front_kernel` 4 mixes each position with
the three before it, as a Canon layer does (arXiv 2512.17351); `front_kernel` 1 is its control, the same residual
layer at the same depth that sees one position only. The kernel starts at zero, so both start as the Llama body.

Research body for `text_config` only: it trains and scores whole blocks; a decode step with a cache is refused,
since the convolution would need the inputs before the step.
"""

from typing import Any

import torch
import torch.nn.functional as F
from torch import nn
from transformers import LlamaConfig, LlamaModel
from transformers.cache_utils import Cache
from transformers.modeling_outputs import BaseModelOutputWithPast

from staticlms_research.position_bodies import _InitializedAsTransformers


class LlamaFrontConvConfig(LlamaConfig):
    model_type = 'llama_frontconv'
    front_kernel: int = 4


class LlamaFrontConvModel(_InitializedAsTransformers, LlamaModel):
    config_class = LlamaFrontConvConfig

    def __init__(self, config: LlamaFrontConvConfig) -> None:
        super().__init__(config)
        self.front_kernel = config.front_kernel
        self.front = nn.Conv1d(config.hidden_size, config.hidden_size, config.front_kernel, groups=config.hidden_size)

    def _init_weights(self, module: nn.Module) -> None:
        if module is getattr(self, 'front', None):
            assert isinstance(module, nn.Conv1d) and module.bias is not None
            nn.init.zeros_(module.weight)
            nn.init.zeros_(module.bias)
            return
        super()._init_weights(module)

    def make_cache(self) -> None:
        return None

    def forward(  # type: ignore[override]
        self,
        input_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        cache: Cache | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> BaseModelOutputWithPast:
        """`LlamaModel.forward` on `inputs_embeds + conv(inputs_embeds)` (staticlms passes no ids).

        Raises:
            ValueError: With a cache that already holds positions: the convolution would need their inputs.
        """
        assert inputs_embeds is not None and input_ids is None
        if cache is not None and cache.get_seq_length() > 0:
            raise ValueError('the front convolution body scores whole sequences; it does not continue a cache')
        x = F.pad(inputs_embeds.transpose(1, 2), (self.front_kernel - 1, 0))
        inputs_embeds = inputs_embeds + self.front(x).transpose(1, 2)
        output: BaseModelOutputWithPast = super().forward(
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            **kwargs,
        )
        return output
