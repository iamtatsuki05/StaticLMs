from typing import Any

import torch
from transformers import AutoModel, GenerationMixin
from transformers.cache_utils import Cache
from transformers.modeling_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast

from staticlm.models.input_embeddings import INPUT_EMBEDDINGS, InputEmbedding, ProjectedInput
from staticlm.models.modeling_utils import StaticTablePreTrainedModel
from staticlm.models.output_embeddings import OUTPUT_EMBEDDINGS, OutputEmbedding
from staticlm.models.static_lm.configuration_static_lm import StaticLMConfig


class StaticLMPreTrainedModel(StaticTablePreTrainedModel):
    """Base of `StaticLMModel` and the models that put a head on it.

    A head model holds a `StaticLMModel` as `model`, so a checkpoint of any head loads into `StaticLMModel` as well.
    The Transformer keeps its own initialization; the modules staticlm adds get the transformers default.
    """

    config_class = StaticLMConfig
    base_model_prefix = 'model'
    _input_embed_layer = 'input_embedding'
    supports_gradient_checkpointing = True
    # Lets `attn_implementation='sdpa'` or `'eager'` reach the Transformer. Flash and flex attention are refused
    # until they have been checked with a Transformer that supports them.
    _supports_sdpa = True


class StaticLMModel(StaticLMPreTrainedModel):
    """The model without a head: an input embedding that reads the static table, then the Transformer of
    `config.text_config`, fed through `inputs_embeds`. The Transformer's own token table is removed.

    `config.input_embedding` decides what the token ids become: a learned table (`learned`), the fixed static rows,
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
        self.input_embedding = INPUT_EMBEDDINGS[InputEmbedding(config.input_embedding)](
            config.vocab_size, config.embedding_size, config.get_text_config().hidden_size
        )
        self.text_model = AutoModel.from_config(config.get_text_config())
        # The input embedding replaces the Transformer's token table. Kept, the table would be a trained parameter
        # that never gets a gradient, which DDP rejects.
        self.text_model.set_input_embeddings(None)
        self.post_init()
        if isinstance(self.input_embedding, ProjectedInput):
            self.input_embedding.copy_static_rows(self.static_table)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        cache: Cache | None = None,
        use_cache: bool | None = None,
        token_type_ids: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> BaseModelOutputWithPast:
        """Hidden states of every position.

        Args:
            input_ids: `(B, T)` token ids.
            attention_mask: `(B, T)`, 0 at padding. Passed to the Transformer.
            position_ids: `(B, T)` positions, passed to the Transformer. `generate` derives them from
                `attention_mask`, so a left-padded prompt starts at position 0.
            cache: The Transformer's key and value cache, when it has one.
            use_cache: Return the cache.
            token_type_ids: Not read: the input embedding is the only token input. sentence-transformers passes the
                tokenizer's `token_type_ids`, and a GPT-2 Transformer would look them up in its removed token table.
            **kwargs: Passed to the Transformer.

        Returns:
            A `BaseModelOutputWithPast` whose `last_hidden_state` is `(B, T, H)`.

        Raises:
            ValueError: When a token would sit at or past the Transformer's `max_position_embeddings`. Unchecked, a
                position embedding lookup would fail with an index error, or a device-side assert on CUDA.
        """
        # The longest sequence of a padded batch has no padding, so its positions run up to this count.
        positions = (cache.get_seq_length() if cache is not None else 0) + input_ids.shape[1]
        limit = self.config.get_text_config().max_position_embeddings
        if positions > limit:
            raise ValueError(
                f'the input needs {positions} positions, but the Transformer has max_position_embeddings={limit}'
            )
        out = self.text_model(
            inputs_embeds=self.input_embedding(input_ids, self.static_table),
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            use_cache=use_cache,
            **kwargs,
        )
        return BaseModelOutputWithPast(
            last_hidden_state=out.last_hidden_state,
            cache=out.cache,
            hidden_states=out.hidden_states,
            attentions=out.attentions,
        )


class StaticLMForCausalLM(StaticLMPreTrainedModel, GenerationMixin):
    """Causal language model: `StaticLMModel` and an output layer. `logits[:, t]` predicts token `t + 1`.

    `config.output_embedding` decides the output layer: a learned matrix (`learned`) or scores against the fixed
    static rows (`static`). Attention is causal only if the Transformer of `config.text_config` is.

    Args:
        config: Model configuration.
        static_table: `(vocab_size, embedding_size)` preprocessed static table; see `StaticLMModel`.
    """

    # The Trainer takes a `forward` with `**kwargs` as one that normalizes its loss by `num_items_in_batch`, and then
    # stops dividing the loss by the gradient accumulation steps. This loss is a plain mean over the batch.
    accepts_loss_kwargs = False

    def __init__(self, config: StaticLMConfig, static_table: torch.Tensor | None = None) -> None:
        super().__init__(config)
        self.model = StaticLMModel(config, static_table)
        self.lm_head = OUTPUT_EMBEDDINGS[OutputEmbedding(config.output_embedding)](
            config.vocab_size, config.embedding_size, config.get_text_config().hidden_size
        )
        self.post_init()

    @property
    def static_table(self) -> torch.Tensor:
        return self.model.static_table

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        cache: Cache | None = None,
        use_cache: bool | None = None,
        labels: torch.Tensor | None = None,
        token_type_ids: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> CausalLMOutputWithPast:
        """Score the next token at every position.

        Args:
            input_ids: `(B, T)` token ids.
            attention_mask: `(B, T)`, 0 at padding.
            position_ids: `(B, T)` positions; see `StaticLMModel.forward`.
            cache: The Transformer's key and value cache, when it has one.
            use_cache: Return the cache.
            labels: `(B, T)` ids, usually `input_ids`. The loss shifts them: `logits[:, t]` is scored against
                `labels[:, t + 1]`. `-100` is ignored.
            token_type_ids: Not read (see `StaticLMModel.forward`). Named here so that `generate` accepts the
                tokenizer's full output, as in `model.generate(**tokenizer(text, return_tensors='pt'))`.
            **kwargs: Passed to `StaticLMModel`.

        Returns:
            A `CausalLMOutputWithPast` with `(B, T, V)` `logits` and, if `labels` is given, the mean token
            cross-entropy `loss`.
        """
        out = self.model(
            input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            use_cache=use_cache,
            **kwargs,
        )
        logits = self.lm_head(out.last_hidden_state, self.static_table)
        loss = None
        if labels is not None:
            loss = self.loss_function(logits=logits, labels=labels, vocab_size=self.config.vocab_size)
        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            cache=out.cache,
            hidden_states=out.hidden_states,
            attentions=out.attentions,
        )
