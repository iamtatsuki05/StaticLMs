from typing import Any

import torch
import torch.nn.functional as F
from torch import nn
from transformers import GenerationMixin, PretrainedConfig, PreTrainedModel
from transformers.modeling_layers import GradientCheckpointingLayer
from transformers.modeling_outputs import BaseModelOutput, CausalLMOutput

from staticlm.models.backbones import TransformerBackbone
from staticlm.models.input_embeddings import ProjectedInput, build_input_embedding
from staticlm.models.output_embeddings import OutputEmbedding, StaticOutput
from staticlm.models.static_lm.configuration_static_lm import StaticLMConfig


class StaticLMPreTrainedModel(PreTrainedModel):
    """Base of the staticlm models: a frozen static table, PyTorch's default initialization and checked
    activation checkpointing.

    A subclass that owns the table calls `_register_static_table` in `__init__` before building its modules.
    """

    config_class: type[PretrainedConfig] = StaticLMConfig
    base_model_prefix = 'static_lm'
    main_input_name = 'input_ids'
    supports_gradient_checkpointing = True

    def _register_static_table(self, config: PretrainedConfig, static_table: torch.Tensor | None) -> None:
        """Store `static_table` as the frozen parameter `static_table`.

        Args:
            config: A config with `vocab_size` and `embedding_size`.
            static_table: `(vocab_size, embedding_size)` preprocessed table. `None` gives an all-zero table, for a
                model whose weights are loaded afterwards.
        """
        expected = (config.vocab_size, config.embedding_size)
        if static_table is None:
            static_table = torch.zeros(expected)
        elif tuple(static_table.shape) != expected:
            raise ValueError(f'static_table has shape {tuple(static_table.shape)}, config expects {expected}')
        # A frozen parameter rather than a buffer: DeepSpeed AutoTP's save (`_replace_module_consolidated_state_dict`,
        # 0.20.x) gathers parameters only and would drop a buffer. The state dict key is the same either way.
        self.register_parameter('static_table', nn.Parameter(static_table.float(), requires_grad=False))

    @classmethod
    def from_pretrained(cls, *args: Any, **kwargs: Any) -> Any:
        """`PreTrainedModel.from_pretrained`, with the static table frozen again.

        transformers (5.x, `core_model_loading.set_param_for_module`) replaces every loaded parameter with a new
        `nn.Parameter` whose `requires_grad` depends only on the dtype, so the loaded table would be trainable.
        """
        loaded = super().from_pretrained(*args, **kwargs)
        model = loaded[0] if isinstance(loaded, tuple) else loaded  # (model, loading_info) with output_loading_info
        model.static_table.requires_grad_(False)
        return loaded

    def _init_weights(self, module: nn.Module) -> None:
        # PyTorch's default initialization, which the reference experiments were trained with.
        # The transformers default (normal with std 0.02) changes the scale of every embedding.
        if isinstance(module, (nn.Linear, nn.Embedding, nn.LayerNorm, nn.GRU, nn.LSTM)):
            module.reset_parameters()

    def activation_checkpointing_enable(
        self,
        activation_checkpointing_kwargs: dict[str, Any] | None = None,
        every_n_layers: int = 1,
        offload: bool = False,
    ) -> None:
        """Recompute each Transformer layer in the backward pass instead of keeping its activations.

        Raises:
            ValueError: When the model has no Transformer layer to recompute.
        """
        if not any(isinstance(module, GradientCheckpointingLayer) for module in self.modules()):
            raise ValueError(
                f'activation checkpointing recomputes Transformer layers, but {self.layer_summary()} has none; '
                'turn activation_checkpointing off'
            )
        super().activation_checkpointing_enable(activation_checkpointing_kwargs, every_n_layers, offload)

    def fit_to_data(self, windows: torch.Tensor) -> None:
        """Set statistics read from training windows `(N, T)` before training. Most models have none."""

    def layer_summary(self) -> str:
        """The config fields that decide whether the model has Transformer layers, for error messages."""
        return f'num_hidden_layers={self.config.num_hidden_layers}'


class StaticLMModel(StaticLMPreTrainedModel):
    """The model without a head: an input embedding and a causal Transformer.

    `config.input_embedding` decides what the tokens read become: a learned table (`learned`), the fixed static rows,
    alone or with a small learned table, or a trained copy of the static rows (`static_init`).

    Args:
        config: Model configuration.
        static_table: `(vocab_size, embedding_size)` preprocessed static table, stored as a frozen parameter and saved
            with the weights. Leave as `None` when the weights will be loaded afterwards.
    """

    static_table: torch.Tensor

    def __init__(self, config: StaticLMConfig, static_table: torch.Tensor | None = None) -> None:
        super().__init__(config)
        self._register_static_table(config, static_table)
        self.input_embedding = build_input_embedding(
            config.input_embedding, config.vocab_size, config.embedding_size, config.hidden_size
        )
        self.backbone = TransformerBackbone(
            config.hidden_size, config.num_hidden_layers, config.num_attention_heads, config.max_position_embeddings
        )
        self.post_init()
        if isinstance(self.input_embedding, ProjectedInput):
            self.input_embedding.copy_static_rows(self.static_table)

    def forward(self, input_ids: torch.Tensor) -> BaseModelOutput:
        """Hidden states of every position given the tokens up to and including it.

        Args:
            input_ids: `(B, T)` token ids. The id `vocab_size` is the BOS.

        Returns:
            A `BaseModelOutput` whose `last_hidden_state` is `(B, T, H)`.
        """
        return BaseModelOutput(last_hidden_state=self.backbone(self.input_embedding(input_ids, self.static_table)))


class StaticLMForCausalLM(StaticLMPreTrainedModel, GenerationMixin):
    """Causal language model: `StaticLMModel` and an output layer.

    It reads an implicit BOS followed by the tokens shifted right and predicts every token from the ones before it.
    `config.output_embedding` decides the output layer: a learned matrix (`learned`) or scores against the fixed
    static rows (`static`).

    Args:
        config: Model configuration.
        static_table: `(vocab_size, embedding_size)` preprocessed static table; see `StaticLMModel`.
    """

    # The Trainer takes a `forward` with `**kwargs` as one that normalizes its loss by `num_items_in_batch`, and then
    # stops dividing the loss by the gradient accumulation steps. This loss is a plain mean over the batch.
    accepts_loss_kwargs = False

    def __init__(self, config: StaticLMConfig, static_table: torch.Tensor | None = None) -> None:
        super().__init__(config)
        self.bos_token_id = config.vocab_size
        lm_head: nn.Linear | StaticOutput
        if OutputEmbedding(config.output_embedding) is OutputEmbedding.STATIC:
            lm_head = StaticOutput(config.vocab_size, config.embedding_size, config.hidden_size)
        else:
            lm_head = nn.Linear(config.hidden_size, config.vocab_size)
        # The head is created before the body so that a seeded model gets the weights it got when both were
        # modules of one model: `StaticLMModel` initializes its weights in its own `post_init`, and those draws
        # used to come after the head's construction.
        self.static_lm = StaticLMModel(config, static_table)
        self.lm_head = lm_head
        self.post_init()

    @property
    def static_table(self) -> torch.Tensor:
        return self.static_lm.static_table

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> CausalLMOutput:
        """Score every token given the tokens before it. `logits[:, t]` predicts token `t`.

        Args:
            input_ids: `(B, T)` token ids.
            attention_mask: Not used. Attention is causal, so padding on the right does not change the positions
                before it; give padded positions the label `-100`.
            labels: `(B, T)` ids to compute the loss against, usually `input_ids`. `-100` is ignored.
            **kwargs: Not used. `generate` passes `return_dict`.

        Returns:
            A `CausalLMOutput` with `(B, T, V)` `logits` and, if `labels` is given, the mean token cross-entropy `loss`.
        """
        shifted = torch.cat([input_ids.new_full((input_ids.shape[0], 1), self.bos_token_id), input_ids[:, :-1]], dim=1)
        states = self.static_lm(shifted).last_hidden_state
        if isinstance(self.lm_head, StaticOutput):
            logits = self.lm_head(states, self.static_table)
        else:
            logits = self.lm_head(states)
        loss = None
        if labels is not None:
            # `logits[:, t]` already predicts `labels[:, t]`, so the labels go in unshifted as `shift_labels`.
            loss = self.loss_function(
                logits=logits, labels=None, vocab_size=self.config.vocab_size, shift_labels=labels
            )
        return CausalLMOutput(loss=loss, logits=logits)

    def prepare_inputs_for_generation(self, input_ids: torch.Tensor, **kwargs: Any) -> dict[str, torch.Tensor]:
        """Inputs of one `generate` step: the tokens so far and one placeholder.

        `generate` reads the next token from the last position, while `forward` scores token `t` at position `t`. The
        placeholder adds the position of the next token; its value is not read. Each step runs a full forward pass:
        the model has no KV cache.
        """
        if input_ids.shape[1] >= self.config.max_position_embeddings:
            raise ValueError(
                f'cannot generate token {input_ids.shape[1] + 1}: max_position_embeddings is '
                f'{self.config.max_position_embeddings}'
            )
        return {'input_ids': F.pad(input_ids, (0, 1))}
