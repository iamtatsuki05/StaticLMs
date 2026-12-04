"""The Llama body of the round-4 pilot 2 (`p1-arch-exploration-4.md` section 7): a prompt read by every layer, a
continuation produced by the top layer only.

A sequence splits at a position P. Positions before P run the Llama body's layers 0..L-1; positions from P on skip
layers 0..L-2 and enter layer L-1 with their input vectors, where they attend to every earlier position's keys and
values of that layer. The parameters are the Llama body's. P is drawn per batch, uniform in `split_min..split_max`,
while training, and is `eval_split` otherwise. Every position is scored in training, as the plain body is.

Generation needs no graph of its own: the prompt runs through the plain Llama body (`as_llama`), whose cache of layer
L-1 then holds what the continuation reads, and each continuation token runs the one-layer Llama body of layer L-1
(`top_layer`) over that cache alone.
"""

import copy
from typing import Any, cast

import torch
from transformers import LlamaConfig, LlamaModel
from transformers.cache_utils import Cache
from transformers.masking_utils import create_causal_mask
from transformers.modeling_outputs import BaseModelOutputWithPast
from transformers.models.llama.modeling_llama import LlamaDecoderLayer

from staticlm import StaticLMForCausalLM
from staticlm_research.loop_body import _shallow
from staticlm_research.position_bodies import _InitializedAsTransformers


class LlamaDeepPromptConfig(LlamaConfig):
    model_type = 'llama_deep_prompt'
    split_min: int = 16
    split_max: int = 256
    eval_split: int = 64


_SPLIT_FIELDS = ('split_min', 'split_max', 'eval_split')


class LlamaDeepPromptModel(_InitializedAsTransformers, LlamaModel):
    config_class = LlamaDeepPromptConfig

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
        """The whole sequence at once (staticlm passes no ids); a cache is refused, see the module's docstring."""
        assert inputs_embeds is not None and input_ids is None
        if use_cache or cache is not None:
            raise ValueError(
                'the deep-prompt body decodes through as_llama and top_layer, not with a cache of its own'
            )
        if position_ids is None:
            position_ids = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device).unsqueeze(0)
        if self.training:
            # A tensor, so that torch.compile does not specialise the graph on each split.
            split = torch.randint(self.config.split_min, self.config.split_max + 1, (), device=inputs_embeds.device)
        else:
            split = torch.tensor(self.config.eval_split, device=inputs_embeds.device)
        mask = create_causal_mask(
            config=self.config, inputs_embeds=inputs_embeds, attention_mask=attention_mask, cache=None,
            position_ids=position_ids,
        )  # fmt: skip
        position_embeddings = self.rotary_emb(inputs_embeds, position_ids=position_ids)
        layers = cast(list[LlamaDecoderLayer], self.layers)

        def run(layer: LlamaDecoderLayer, hidden: torch.Tensor) -> torch.Tensor:
            return layer(
                hidden, attention_mask=mask, position_embeddings=position_embeddings, position_ids=position_ids,
                **kwargs,
            )  # fmt: skip

        hidden = inputs_embeds
        # The lower layers also run on the continuation, whose outputs are dropped: causal attention keeps them out
        # of the prompt, and the shapes stay those of the plain body.
        for layer in layers[:-1]:
            hidden = run(layer, hidden)
        hidden = torch.where((position_ids < split)[..., None], hidden, inputs_embeds)
        return BaseModelOutputWithPast(last_hidden_state=self.norm(run(layers[-1], hidden)))


def _view(model: StaticLMForCausalLM, layers: list[LlamaDecoderLayer]) -> StaticLMForCausalLM:
    """`model` with a plain Llama body of `layers` (shared, not copied); `model` is left as it was."""
    body = model.model.text_model
    assert isinstance(body, LlamaDeepPromptModel)
    fields = {k: v for k, v in body.config.to_dict().items() if k not in ('model_type', *_SPLIT_FIELDS)}
    text_config = LlamaConfig(**fields | {'num_hidden_layers': len(layers), 'use_cache': True})
    copies = []
    for i, layer in enumerate(layers):
        copied = _shallow(layer)
        copied.self_attn = _shallow(layer.self_attn)
        copied.self_attn.layer_idx = i
        copies.append(copied)
    view: LlamaModel = _shallow(body)
    view.__class__ = LlamaModel
    view.config = text_config
    view.layers = torch.nn.ModuleList(copies)
    plain = _shallow(model)
    plain.config = copy.deepcopy(model.config)
    plain.config.text_config = text_config
    plain.model = _shallow(model.model)
    plain.model.config = plain.config
    plain.model.text_model = view
    return plain


def as_llama(model: StaticLMForCausalLM) -> StaticLMForCausalLM:
    """The plain Llama body of the same layers: what the prompt runs through."""
    return _view(model, list(cast(list[LlamaDecoderLayer], model.model.text_model.layers)))


def top_layer(model: StaticLMForCausalLM) -> StaticLMForCausalLM:
    """The one-layer Llama body of the top layer: what each continuation token runs through, over the cache of the
    top layer alone. staticlm's ONNX export takes it as it is."""
    return _view(model, [cast(list[LlamaDecoderLayer], model.model.text_model.layers)[-1]])
