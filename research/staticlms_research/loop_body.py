"""The looped Llama body of the round-3 pilot A (`p1-arch-exploration-3.md`): the Llama body's layers applied
`num_loops` times in order (layers 0..L-1, then 0..L-1 again), the same weights at every pass, then the final norm.
It does `num_loops` times the Llama body's multiply-adds at its parameter count.

With a cache, pass p keeps its keys and values in slots p L .. p L + L - 1, so that the second pass attends to the
second pass's keys of earlier positions. `unrolled` writes the model as the plain Llama body of `num_loops` x L
layers whose layer p L + i holds layer i's tensors, which staticlms' ONNX export takes as it is.
"""

import copy
from typing import Any, cast

import torch
from transformers import LlamaConfig, LlamaModel
from transformers.cache_utils import Cache, DynamicCache, DynamicLayer
from transformers.masking_utils import create_causal_mask
from transformers.modeling_outputs import BaseModelOutputWithPast
from transformers.models.llama.modeling_llama import LlamaDecoderLayer

from staticlms import StaticLMForCausalLM
from staticlms_research.position_bodies import _InitializedAsTransformers


class LlamaLoopConfig(LlamaConfig):
    model_type = 'llama_loop'
    num_loops: int = 2


class LlamaLoopModel(_InitializedAsTransformers, LlamaModel):
    config_class = LlamaLoopConfig

    def forward(  # type: ignore[override]
        self,
        input_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        cache: Cache | None = None,
        inputs_embeds: torch.Tensor | None = None,
        use_cache: bool | None = None,
        **kwargs: Any,
    ) -> BaseModelOutputWithPast:
        """`LlamaModel.forward` with the layers run `num_loops` times (staticlms passes no ids)."""
        assert inputs_embeds is not None and input_ids is None
        layers = len(self.layers)
        if use_cache and cache is None:
            cache = DynamicCache()
        if isinstance(cache, DynamicCache):
            # A cache built from the config holds one slot per layer; the passes after the first need theirs.
            cache.layers.extend(DynamicLayer() for _ in range(len(cache.layers), self.config.num_loops * layers))
        if position_ids is None:
            seen = cache.get_seq_length() if cache is not None else 0
            position_ids = (torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device) + seen).unsqueeze(0)
        mask = create_causal_mask(
            config=self.config,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            cache=cache,
            position_ids=position_ids,
        )
        hidden = inputs_embeds
        position_embeddings = self.rotary_emb(hidden, position_ids=position_ids)
        for loop in range(self.config.num_loops):
            for i, layer in enumerate(cast(list[LlamaDecoderLayer], self.layers)):
                if cache is not None:  # the attention writes its keys and values at its layer_idx
                    layer.self_attn.layer_idx = loop * layers + i
                hidden = layer(
                    hidden,
                    attention_mask=mask,
                    position_embeddings=position_embeddings,
                    position_ids=position_ids,
                    cache=cache,
                    use_cache=use_cache,
                    **kwargs,
                )
                layer.self_attn.layer_idx = i
        return BaseModelOutputWithPast(last_hidden_state=self.norm(hidden), cache=cache)


def _shallow[M: torch.nn.Module](module: M) -> M:
    """A copy of `module` that shares its parameters, buffers and submodules, with submodules of its own to set."""
    copied = copy.copy(module)
    copied._modules = dict(module._modules)
    return copied


def unrolled(model: StaticLMForCausalLM) -> StaticLMForCausalLM:
    """`model` with its looped body written as the plain Llama body of `num_loops` x L layers, layer p L + i holding
    the very tensors of layer i (shared, not copied), so that an ONNX export holds each weight once. `model` is left
    as it was."""
    body = model.model.text_model
    assert isinstance(body, LlamaLoopModel)
    loops, layers = body.config.num_loops, len(body.layers)
    fields = {k: v for k, v in body.config.to_dict().items() if k not in ('model_type', 'num_loops')}
    text_config = LlamaConfig(**fields | {'num_hidden_layers': loops * layers})
    passes = []
    for loop in range(loops):
        for i, layer in enumerate(cast(list[LlamaDecoderLayer], body.layers)):
            copied = _shallow(layer)
            copied.self_attn = _shallow(layer.self_attn)
            copied.self_attn.layer_idx = loop * layers + i
            passes.append(copied)
    view: LlamaModel = _shallow(body)
    view.__class__ = LlamaModel
    view.config = text_config
    view.layers = torch.nn.ModuleList(passes)
    plain = _shallow(model)
    plain.config = copy.deepcopy(model.config)
    plain.config.text_config = text_config
    plain.model = _shallow(model.model)
    plain.model.config = plain.config
    plain.model.text_model = view
    return plain
