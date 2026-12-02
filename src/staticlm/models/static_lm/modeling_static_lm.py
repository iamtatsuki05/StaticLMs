import inspect
import logging
from typing import TYPE_CHECKING, Any, ClassVar

import torch
import torch.nn.functional as F
from torch import nn
from transformers import AutoModel, GenerationMixin, PreTrainedTokenizerFast
from transformers import initialization as init
from transformers.cache_utils import Cache
from transformers.modeling_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast, MaskedLMOutput
from transformers.models.auto.auto_factory import _get_model_class
from transformers.models.auto.modeling_auto import MODEL_MAPPING

from staticlm.models.input_embeddings import INPUT_EMBEDDINGS, InputEmbedding, ProjectedInput
from staticlm.models.modeling_utils import StaticTablePreTrainedModel
from staticlm.models.output_embeddings import OUTPUT_EMBEDDINGS, OutputCost, OutputEmbedding, ProjectedOutput
from staticlm.models.static_lm.configuration_static_lm import StaticLMConfig

if TYPE_CHECKING:
    from model2vec import StaticModel

logger = logging.getLogger(__name__)

EXPORT_ROWS = 4096
"""Token ids per input embedding call in `to_static_model`, which bounds its memory at large vocabularies."""


def _packed_attention(
    document_ids: torch.Tensor, causal: bool, dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor]:
    """The 4D additive attention mask and the positions of packed rows.

    Args:
        document_ids: `(B, T)` number of each token's document within its row, the same for the padding of a row. A
            document is a run of one id.
        causal: Let a token attend to the earlier tokens of its document only, else to all of them.
        dtype: dtype of the mask, that of the Transformer's input.

    Returns:
        `(B, 1, T, T)` mask, 0 where a token may attend and the dtype's minimum elsewhere, and `(B, T)` positions that
        start at 0 with each document.
    """
    length = document_ids.shape[1]
    # A document starts wherever the id changes, so an id that comes back further on starts a new document, for the
    # mask as for the positions.
    starts = torch.ones_like(document_ids, dtype=torch.bool)
    starts[:, 1:] = document_ids[:, 1:] != document_ids[:, :-1]
    segments = starts.cumsum(dim=1)
    allowed = segments[:, :, None] == segments[:, None, :]
    if causal:
        allowed &= torch.ones(length, length, dtype=torch.bool, device=document_ids.device).tril()
    mask = torch.zeros(allowed.shape, dtype=dtype, device=document_ids.device).masked_fill_(
        ~allowed, torch.finfo(dtype).min
    )
    index = torch.arange(length, device=document_ids.device).expand_as(document_ids)
    positions = index - torch.cummax(torch.where(starts, index, 0), dim=1).values
    return mask[:, None], positions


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

        One row per token id, `vocab_size` rows of width `hidden_size`: the vector each token contributes to the
        Transformer's input, the output of the input embedding for that token alone. For `learned` that is the
        learned row; for the other modes, the projection of the token's static row, small row or both. The
        Transformer adds positions after that, so no position is in the rows. Save the result with
        `save_pretrained` in a directory of its own: its `config.json` is model2vec's, not the model's.

        Args:
            tokenizer: The model's tokenizer, with one token per row.
            normalize: model2vec's `normalize`: scale each text embedding to length 1.

        Returns:
            The `StaticModel`.

        Raises:
            TypeError: The tokenizer is not a transformers fast tokenizer (a `tokenizers.Tokenizer` alone, say).
            ValueError: The tokenizer's vocabulary is not `vocab_size` tokens.
            ImportError: model2vec is not installed.
        """
        if not isinstance(tokenizer, PreTrainedTokenizerFast):
            raise TypeError(
                f'to_static_model needs a transformers fast tokenizer (AutoTokenizer.from_pretrained), got '
                f'{type(tokenizer).__name__}'
            )
        tokens = tokenizer.backend_tokenizer.get_vocab_size()
        if tokens != self.config.vocab_size:
            raise ValueError(
                f'the tokenizer has {tokens} tokens, but the model has vocab_size={self.config.vocab_size}'
            )
        try:
            from model2vec import StaticModel
        except ImportError as error:
            raise ImportError("to_static_model needs model2vec: pip install 'staticlm[model2vec]'") from error
        model = self.base_model
        assert isinstance(model, StaticLMModel)
        ids = torch.arange(self.config.vocab_size, device=model.static_table.device)
        with torch.no_grad():
            rows = torch.cat(
                [model.input_embedding(batch[None], model.static_table)[0] for batch in ids.split(EXPORT_ROWS)]
            )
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

    def _init_weights(self, module: nn.Module) -> None:
        super()._init_weights(module)
        # Also runs on the weights a checkpoint lacks, such as the trained rows of a static_init body loaded from a
        # static one.
        if isinstance(module, ProjectedInput) and module.rows_table is not None:
            init.copy_(module.rows_table, self.static_table)

    def check_packing(self) -> bool:
        """Whether the Transformer attends causally, for the mask of packed rows (`document_ids`).

        Raises:
            ValueError: A layer attends within a window (ModernBERT's `local_attention`, a `sliding_window`), which
                a full mask per document would widen; or no attention module declares `is_causal`.
        """
        text_config = self.config.get_text_config()
        layer_types = getattr(text_config, 'layer_types', None)
        if layer_types is not None:
            windowed = sorted(set(layer_types) - {'full_attention'})
        else:
            windowed = ['sliding_window'] if getattr(text_config, 'sliding_window', None) is not None else []
        if windowed:
            raise ValueError(
                f'packing needs full attention in every layer, but {text_config.model_type} has layers of '
                f'{", ".join(map(repr, windowed))}; set packing: false, or for ModernBERT '
                'global_attn_every_n_layers: 1 in text_config'
            )
        # transformers' create_causal_mask builds a bidirectional mask for a config with is_causal false, whatever
        # its attention modules declare.
        if getattr(text_config, 'is_causal', True) is False:
            return False
        # A causal Transformer declares it on its self-attention; its cross-attention, if any, declares False.
        declared = {m.is_causal for m in self.text_model.modules() if isinstance(getattr(m, 'is_causal', None), bool)}
        if not declared:
            raise ValueError(
                f'packing cannot tell whether {text_config.model_type} attends causally: no module declares is_causal'
            )
        return True in declared

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        cache: Cache | None = None,
        use_cache: bool | None = None,
        token_type_ids: torch.Tensor | None = None,
        document_ids: torch.Tensor | None = None,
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
            document_ids: `(B, T)` document of each token of packed rows (`staticlm.data_collator`). In place of
                `attention_mask` and `position_ids`: each token attends only to its own document, as the Transformer
                would attend to that document alone, at positions that start at 0 with each document. Not with a cache.
            **kwargs: Passed to the Transformer.

        Returns:
            A `BaseModelOutputWithPast` whose `last_hidden_state` is `(B, T, H)`.

        Raises:
            ValueError: When a token would sit at or past the Transformer's `max_position_embeddings`. Unchecked, a
                position embedding lookup would fail with an index error, or a device-side assert on CUDA. With
                `document_ids`, also with a cache, `attention_mask` or `position_ids`, or a Transformer that
                `check_packing` refuses.
        """
        # The longest sequence of a padded batch has no padding, so its positions run up to this count.
        positions = (cache.get_seq_length() if cache is not None else 0) + input_ids.shape[1]
        limit = self.config.get_text_config().max_position_embeddings
        if positions > limit:
            raise ValueError(
                f'the input needs {positions} positions, but the Transformer has max_position_embeddings={limit}'
            )
        inputs_embeds = self.input_embedding(input_ids, self.static_table)
        if document_ids is not None:
            if cache is not None:
                raise ValueError('document_ids are for packed training and scoring, not with a cache (generate)')
            for name, given in (('attention_mask', attention_mask), ('position_ids', position_ids)):
                if given is not None:
                    raise ValueError(f'document_ids make the attention mask and the positions; got {name} too')
            attention_mask, position_ids = _packed_attention(document_ids, self.check_packing(), inputs_embeds.dtype)
        out = self.text_model(
            inputs_embeds=inputs_embeds,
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


class StaticLMHeadModel(StaticLMPreTrainedModel):
    """Base of the models that put an output layer `lm_head` on a `StaticLMModel` held as `model`.

    `config.output_embedding` decides the output layer. It scores against the input's static table, or against a
    separate output table held as the frozen parameter `output_static_table` when `config.output_embedding_size` is
    set. With `config.output_static_unit` it scores against the rows of that table scaled to length 1, held as the
    buffer `output_unit_table`.
    """

    model: StaticLMModel
    output_static_table: torch.Tensor
    output_unit_table: torch.Tensor
    # Every rank fills it from the same frozen table, so DDP need not broadcast its V x D values at every step.
    _ddp_params_and_buffers_to_ignore: ClassVar[tuple[str, ...]] = ('output_unit_table',)

    @property
    def static_table(self) -> torch.Tensor:
        return self.model.static_table

    def _add_lm_head(self, config: StaticLMConfig, output_static_table: torch.Tensor | None, hidden_size: int) -> None:
        """Build the output layer `lm_head` of a head model, and hold its separate output table if the config has one.

        Call before `post_init`, whose `_init_weights` starts the trained rows of `lm_head`.

        Raises:
            ValueError: The config breaks a rule of `StaticLMConfig.validate_staticlm`, which `from_pretrained`
                keyword arguments and attribute assignments skip.
        """
        config.validate_staticlm()
        if config.output_embedding_size is not None:
            self._register_static_table(config, output_static_table, prefix='output_')
        elif output_static_table is not None:
            raise ValueError('output_static_table was given, but config.output_embedding_size is None')
        if config.output_static_unit:
            # Scaled once rather than in every forward pass, which would add a pass over the (V, D) table to each
            # generated token. Not saved: from_pretrained rebuilds a buffer that is not saved after loading the
            # weights and fills it through `_init_weights`, and load_state_dict runs the hook.
            self.register_buffer('output_unit_table', torch.empty_like(self._stored_output_table), persistent=False)
            self.register_load_state_dict_post_hook(_scale_output_rows)
        self.lm_head = OUTPUT_EMBEDDINGS[OutputEmbedding(config.output_embedding)](
            config.vocab_size, self.output_table.shape[1], hidden_size, config.output_small_size
        )

    def _init_weights(self, module: nn.Module) -> None:
        super()._init_weights(module)
        # Also runs on the weights a checkpoint lacks, such as an output layer put on a saved body.
        if isinstance(module, ProjectedOutput):
            init.zeros_(module.bias)
            if module.small is not None:
                init.normal_(module.small, std=module.row_scale * module.small.shape[1] ** -0.5)
            if module.rows_table is not None:
                init.copy_(module.rows_table, self._stored_output_table)
        if module is self and self.config.output_static_unit:
            _scale_output_rows(self)

    @property
    def _stored_output_table(self) -> torch.Tensor:
        if self.config.output_embedding_size is not None:
            return self.output_static_table
        return self.static_table

    @property
    def output_table(self) -> torch.Tensor:
        """The `(V, D)` table the output layer scores against: the separate output table, else the input's table,
        with its rows scaled to length 1 under `config.output_static_unit`."""
        if self.config.output_static_unit:
            return self.output_unit_table
        return self._stored_output_table

    def output_cost(self) -> OutputCost:
        """Trained and frozen parameters and per-token multiply-accumulates of the output layer `lm_head`."""
        return self.lm_head.cost()


def _scale_output_rows(model: nn.Module, incompatible_keys: object = None) -> None:
    """Fill `output_unit_table` from the output table, with every row scaled to length 1 (0 stays 0).

    Also the load_state_dict post hook of a model with `output_static_unit`, which ignores `incompatible_keys`.
    """
    assert isinstance(model, StaticLMHeadModel)
    with torch.no_grad():
        model.output_unit_table.copy_(F.normalize(model._stored_output_table, dim=-1))


class StaticLMForCausalLM(StaticLMHeadModel, GenerationMixin):
    """Causal language model: `StaticLMModel` and an output layer. `logits[:, t]` predicts token `t + 1`.

    `config.output_embedding` decides the output layer: a learned matrix (`learned`) or a learned map scored against
    static rows, a small learned table or both (see `StaticLMConfig`). Attention is causal only if the Transformer of
    `config.text_config` is: a bidirectional one (`bert`, `modernbert`, ...) sees the tokens it is asked to predict,
    so its loss falls toward 0 without learning a language model. `StaticLMForMaskedLM` is the model for a
    bidirectional Transformer.

    Args:
        config: Model configuration.
        static_table: `(vocab_size, embedding_size)` preprocessed static table; see `StaticLMModel`.
        output_static_table: `(vocab_size, output_embedding_size)` preprocessed table the output layer scores against
            in place of `static_table`, when `config.output_embedding_size` is set. Stored as the frozen parameter
            `output_static_table`; leave as `None` when the weights will be loaded afterwards.
    """

    # The Trainer takes a `forward` with `**kwargs` as one that normalizes its loss by `num_items_in_batch`, and then
    # stops dividing the loss by the gradient accumulation steps. This loss is a plain mean over the batch.
    accepts_loss_kwargs = False

    def __init__(
        self,
        config: StaticLMConfig,
        static_table: torch.Tensor | None = None,
        output_static_table: torch.Tensor | None = None,
    ) -> None:
        super().__init__(config)
        self.model = StaticLMModel(config, static_table)
        self._add_lm_head(config, output_static_table, config.get_text_config().hidden_size)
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
        logits = self.lm_head(out.last_hidden_state, self.output_table)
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


class StaticLMForMaskedLM(StaticLMHeadModel):
    """Masked language model: `StaticLMModel`, a transform and an output layer. `logits[:, t]` predicts token `t`.

    The model for a bidirectional Transformer (`bert`, `modernbert`, ...) in `config.text_config`; its trained
    `StaticLMModel` is a sentence encoder. As in the masked language model heads of transformers (BERT, RoBERTa,
    ModernBERT), a dense layer, GELU and LayerNorm sit between the Transformer and the output layer, so the hidden
    states that sentence-transformers pools need not be scores over the vocabulary themselves.
    `config.output_embedding` decides the output layer, as in `StaticLMForCausalLM`.

    Args:
        config: Model configuration.
        static_table: `(vocab_size, embedding_size)` preprocessed static table; see `StaticLMModel`.
        output_static_table: Separate table of the output layer; see `StaticLMForCausalLM`.
    """

    # See StaticLMForCausalLM: the loss is a plain mean over the masked tokens of the batch.
    accepts_loss_kwargs = False

    def __init__(
        self,
        config: StaticLMConfig,
        static_table: torch.Tensor | None = None,
        output_static_table: torch.Tensor | None = None,
    ) -> None:
        super().__init__(config)
        hidden_size = config.get_text_config().hidden_size
        self.model = StaticLMModel(config, static_table)
        self.transform = nn.Sequential(nn.Linear(hidden_size, hidden_size), nn.GELU(), nn.LayerNorm(hidden_size))
        self._add_lm_head(config, output_static_table, hidden_size)
        self.post_init()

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
        logits = self.lm_head(self.transform(out.last_hidden_state), self.output_table)
        loss = None
        if labels is not None:
            loss = self.loss_function(logits=logits, labels=labels, vocab_size=self.config.vocab_size)
        return MaskedLMOutput(loss=loss, logits=logits, hidden_states=out.hidden_states, attentions=out.attentions)
