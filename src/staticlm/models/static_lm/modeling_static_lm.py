import inspect
import logging
from typing import TYPE_CHECKING, Any

import torch
from torch import nn
from transformers import AutoModel, GenerationMixin, PreTrainedTokenizerFast
from transformers.cache_utils import Cache
from transformers.modeling_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast, MaskedLMOutput
from transformers.models.auto.auto_factory import _get_model_class
from transformers.models.auto.modeling_auto import MODEL_MAPPING

from staticlm.models.input_embeddings import INPUT_EMBEDDINGS, InputEmbedding, ProjectedInput
from staticlm.models.modeling_utils import StaticTablePreTrainedModel
from staticlm.models.output_embeddings import OUTPUT_EMBEDDINGS, OutputEmbedding
from staticlm.models.static_lm.configuration_static_lm import StaticLMConfig

if TYPE_CHECKING:
    from model2vec import StaticModel

logger = logging.getLogger(__name__)

EXPORT_ROWS = 4096
"""Token ids per input embedding call in `to_static_model`, which bounds its memory at large vocabularies."""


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

    def to_static_model(self, tokenizer: PreTrainedTokenizerFast, normalize: bool = False) -> 'StaticModel':
        """The model's token rows as a model2vec `StaticModel`, which embeds a text as the mean of its rows.

        One row per token id, `vocab_size` rows: the trained copy of the static rows for `static_init` (width
        `embedding_size`), and otherwise what the input embedding gives the Transformer for that token alone (width
        `hidden_size`): the learned row for `learned`, the projected rows for `static_small` and `small_only`. The
        Transformer adds positions after that, so no position is in the rows. Save the result with
        `save_pretrained` in a directory of its own: its `config.json` is model2vec's, not the model's.

        Args:
            tokenizer: The model's tokenizer, with one token per row.
            normalize: model2vec's `normalize`: scale each text embedding to length 1.

        Returns:
            The `StaticModel`.

        Raises:
            ValueError: For `static` and `static_unit`, whose rows are the fixed static table and so would give back
                the model it was read from, untrained; and for a tokenizer whose vocabulary is not `vocab_size`.
            ImportError: model2vec is not installed.
        """
        try:
            from model2vec import StaticModel
        except ImportError as error:
            raise ImportError("to_static_model needs model2vec: pip install 'staticlm[model2vec]'") from error
        mode = InputEmbedding(self.config.input_embedding)
        if mode in (InputEmbedding.STATIC, InputEmbedding.STATIC_UNIT):
            raise ValueError(
                f'input_embedding={mode.value!r} reads the fixed static table, so its rows are the static model it '
                f'was read from ({self.config.static_model_name_or_path}); use that model instead'
            )
        model = self.base_model
        assert isinstance(model, StaticLMModel)
        embedding = model.input_embedding
        with torch.no_grad():
            if mode is InputEmbedding.STATIC_INIT:
                assert isinstance(embedding, ProjectedInput) and embedding.rows_table is not None
                rows = embedding.rows_table.detach()
            else:
                ids = torch.arange(self.config.vocab_size, device=model.static_table.device)
                rows = torch.cat([embedding(batch[None], model.static_table)[0] for batch in ids.split(EXPORT_ROWS)])
        return StaticModel(rows.float().cpu().numpy(), tokenizer.backend_tokenizer, normalize=normalize)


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
        text_config = config.get_text_config()
        self.input_embedding = INPUT_EMBEDDINGS[InputEmbedding(config.input_embedding)](
            config.vocab_size, config.embedding_size, text_config.hidden_size
        )
        # BERT and RoBERTa build a pooler over the first position unless told not to. Only the hidden states are
        # returned, so the pooler would be a trained parameter that never gets a gradient, which DDP rejects.
        # The class AutoModel.from_config builds, picked among several (Funnel) by `architectures` as it does.
        text_model_class = _get_model_class(text_config, MODEL_MAPPING)
        pooler = (
            {'add_pooling_layer': False}
            if 'add_pooling_layer' in inspect.signature(text_model_class).parameters
            else {}
        )
        self.text_model = AutoModel.from_config(text_config, **pooler)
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
            # Encoders such as ModernBERT return a `BaseModelOutput`, which has no cache field.
            cache=out.get('cache'),
            hidden_states=out.hidden_states,
            attentions=out.attentions,
        )


class StaticLMForCausalLM(StaticLMPreTrainedModel, GenerationMixin):
    """Causal language model: `StaticLMModel` and an output layer. `logits[:, t]` predicts token `t + 1`.

    `config.output_embedding` decides the output layer: a learned matrix (`learned`) or scores against the fixed
    static rows (`static`). Attention is causal only if the Transformer of `config.text_config` is: a bidirectional
    one (`bert`, `modernbert`, ...) sees the tokens it is asked to predict, so its loss falls toward 0 without learning
    a language model. `StaticLMForMaskedLM` is the model for a bidirectional Transformer.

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
        # A warning, not an error: transformers has no config field that says whether a Transformer is causal
        # (`is_decoder` is False for the causal GPT-NeoX and absent from the bidirectional ModernBERT). The
        # attention modules' `is_causal`, which transformers' attention functions read, is a module attribute that
        # a Transformer need not define.
        bidirectional = sorted(
            {type(m).__name__ for m in self.model.text_model.modules() if getattr(m, 'is_causal', None) is False}
        )
        if bidirectional:
            logger.warning(
                f'{bidirectional} of text_config ({config.get_text_config().model_type}) attend in both directions, '
                'so StaticLMForCausalLM would see the tokens it predicts; use StaticLMForMaskedLM for this Transformer'
            )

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
            token_type_ids=token_type_ids,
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


class StaticLMForMaskedLM(StaticLMPreTrainedModel):
    """Masked language model: `StaticLMModel`, a transform and an output layer. `logits[:, t]` predicts token `t`.

    The model for a bidirectional Transformer (`bert`, `modernbert`, ...) in `config.text_config`; its trained
    `StaticLMModel` is a sentence encoder. As in the masked language model heads of transformers (BERT, RoBERTa,
    ModernBERT), a dense layer, GELU and LayerNorm sit between the Transformer and the output layer, so the hidden
    states that sentence-transformers pools need not be scores over the vocabulary themselves.
    `config.output_embedding` decides the output layer, as in `StaticLMForCausalLM`.

    Args:
        config: Model configuration.
        static_table: `(vocab_size, embedding_size)` preprocessed static table; see `StaticLMModel`.
    """

    # See StaticLMForCausalLM: the loss is a plain mean over the masked tokens of the batch.
    accepts_loss_kwargs = False

    def __init__(self, config: StaticLMConfig, static_table: torch.Tensor | None = None) -> None:
        super().__init__(config)
        hidden_size = config.get_text_config().hidden_size
        self.model = StaticLMModel(config, static_table)
        self.transform = nn.Sequential(nn.Linear(hidden_size, hidden_size), nn.GELU(), nn.LayerNorm(hidden_size))
        self.lm_head = OUTPUT_EMBEDDINGS[OutputEmbedding(config.output_embedding)](
            config.vocab_size, config.embedding_size, hidden_size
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
        labels: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> MaskedLMOutput:
        """Score every position's own token.

        Args:
            input_ids: `(B, T)` token ids, with some replaced by `[MASK]` (`DataCollatorForLanguageModeling`).
            attention_mask: `(B, T)`, 0 at padding.
            position_ids: `(B, T)` positions; see `StaticLMModel.forward`.
            labels: `(B, T)` original ids at the masked positions and `-100` elsewhere. Not shifted.
            **kwargs: Passed to `StaticLMModel`, which also takes the tokenizer's `token_type_ids`.

        Returns:
            A `MaskedLMOutput` with `(B, T, V)` `logits` and, if `labels` is given, the mean cross-entropy `loss`
            over the positions whose label is not `-100`.
        """
        out = self.model(input_ids, attention_mask=attention_mask, position_ids=position_ids, **kwargs)
        logits = self.lm_head(self.transform(out.last_hidden_state), self.static_table)
        loss = None
        if labels is not None:
            loss = self.loss_function(logits=logits, labels=labels, vocab_size=self.config.vocab_size)
        return MaskedLMOutput(loss=loss, logits=logits, hidden_states=out.hidden_states, attentions=out.attentions)
