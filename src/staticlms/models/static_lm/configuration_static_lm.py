import difflib
from collections.abc import Iterable
from typing import Any, ClassVar

from huggingface_hub.dataclasses import strict
from transformers import AutoConfig, PreTrainedConfig
from transformers.configuration_utils import SubConfigSpec

DEFAULT_TEXT_CONFIG: dict[str, Any] = {
    'model_type': 'gpt2',
    # `StaticLMModel` removes the Transformer's token table after building it: one row keeps the build small.
    'vocab_size': 1,
    'bos_token_id': None,
    'eos_token_id': None,
}
"""Default `GPT2Config` overrides when `text_config` is `None`.

Uses standard 12-layer GPT-2 dimensions (width 768, 12 heads, `gelu_new`, dropout 0.1, 1,024 positions) while
setting `vocab_size=1` because `StaticLMModel` discards the backbone token table, and clearing `bos_token_id` and
`eos_token_id` so they do not default to GPT-2 token ID 50,256."""

CLASSIFIER_POOLING = ('mean', 'cls')
"""Supported pooling modes for `StaticLMConfig.classifier_pooling`."""

TEXT_CONFIG_FIELDS = ('hidden_size', 'num_hidden_layers', 'num_attention_heads', 'max_position_embeddings')

_RECORDED = 'records the Hub repository of the table (null for a local directory, whose path is not recorded)'
RETIRED_FIELDS = {
    'num_layers': 'text_config.num_hidden_layers',
    'num_heads': 'text_config.num_attention_heads',
    'max_positions': 'text_config.max_position_embeddings',
    'static_dim': 'embedding_size',
    'static_model_name_or_path': f'static_model_id, which {_RECORDED}',
    'output_static_model_name_or_path': f'output_static_model_id, which {_RECORDED}',
}
"""Retired config field names mapped to their replacements, rejected on load so stale keys cannot be ignored."""


def _is_dropout_field(name: str) -> bool:
    # GPT-2 names its dropout rates `*_pdrop`; BERT, Llama, ModernBERT and others `*dropout*`.
    return 'dropout' in name or name.endswith('pdrop')


@strict
class StaticLMConfig(PreTrainedConfig):
    """Configuration class for `StaticLMModel` and its task heads.

    Wraps a sequence backbone configuration (`text_config`) for any Hugging Face `AutoModel` that accepts
    `inputs_embeds` (or `mixer_body` for RWKV-7). The backbone `model_type` determines whether attention is causal
    (`gpt2`, `llama`, `lfm2`, ...) or bidirectional (`bert`, `modernbert`, ...). Top-level fields configure the static
    and learned input/output embedding layers. Default dimensions match `minishlab/potion-base-8M`.

    Args:
        text_config (`dict` or `PreTrainedConfig`, *optional*):
            Backbone configuration or a dictionary containing `model_type` and backbone fields. Defaults to
            `GPT2Config(**DEFAULT_TEXT_CONFIG)` when `None`. Passing a dictionary requires `model_type` and every
            dropout field (`*dropout*` or `*_pdrop`) whose backbone default is non-zero (for example, GPT-2 and BERT
            default to `0.1`, so pass `0.0` explicitly to disable dropout).
        vocab_size (`int`, *optional*, defaults to `29528`):
            Number of vocabulary tokens and static table rows.
        embedding_size (`int`, *optional*, defaults to `256`):
            Column width of the input static embedding table.
        input_embedding (`str`, *optional*, defaults to `'learned'`):
            Key in `INPUT_EMBEDDINGS`: `'learned'` (standard trainable embedding table), `'static'` (frozen static
            rows projected to `hidden_size`), `'static_small'` (frozen static rows concatenated with a 64-dim learned
            table), `'static_unit'` (unit-normalized frozen static rows), `'small_only'` (64-dim learned table
            projected to `hidden_size`), or `'static_init'` (trainable copy initialized from the static table).
            `'learned_proj'` projects a trainable table of model width. `'static_direct'` reads frozen rows
            without a projection and requires the table width to match the model width.
        input_proj_init (`str`, *optional*, defaults to `'random'`):
            Set to `'identity'` for a square `'static'` or `'learned_proj'` projection with zero initial bias.
        output_embedding (`str`, *optional*, defaults to `'learned'`):
            Key in `OUTPUT_EMBEDDINGS`: `'learned'` (trainable linear head), `'static'` (linear projection scored
            against frozen static rows), `'static_small'` (scored against frozen static rows plus a learned table of
            width `output_small_size`), `'static_init'` (scored against a trainable copy initialized from the static
            rows), `'small_only'` (low-rank head of width `output_small_size` without static rows), or `'tied'` (shares
            the unprojected matrix of `'learned'` or `'learned_proj'` plus a learned bias).
        static_model_id (`str`, *optional*):
            Hugging Face Hub repository ID of the source model2vec table, or `None` when loaded from a local directory
            (local paths are omitted so checkpoints never leak host paths). Provenance metadata only, set by
            `from_model2vec`; `from_pretrained` loads static tables directly from the checkpoint weights.
        static_model_revision (`str`, *optional*):
            Resolved Git commit hash of `static_model_id`, or `None` for a local directory.
        static_model_sha256 (`str`, *optional*):
            Hex SHA-256 digest of the source `model.safetensors` file.
        static_table_random_seed (`int`, *optional*):
            Seed used when replacing the input static table with standard normal noise for random-table baselines.
        static_table_rows (`int`, *optional*):
            Original row count of the source static table when truncated to its first `vocab_size` rows to match a
            prefix tokenizer (`tokenizer_name_or_path` in `from_model2vec`). `None` when the full table is used.
        output_small_size (`int`, *optional*, defaults to `0`):
            Width of the learned output table for `output_embedding='static_small'` and `'small_only'`. Must be
            positive for those two modes and `0` for all others.
        output_embedding_size (`int`, *optional*):
            Column width of a separate output static table, only for output layers that use static rows (`'static'`,
            `'static_small'`, `'static_init'`). When `None` (default), static output modes reuse the input static
            table. When set, `'static'` and `'static_small'` store the separate table in the `output_static_table`
            buffer, and `'static_init'` copies it into `lm_head.rows_table` at initialization.
        output_static_unit (`bool`, *optional*, defaults to `False`):
            Normalize frozen output static rows to unit L2 norm before scoring (`output_embedding='static'` or
            `'static_small'` only). For `'static'`, computes `logits[v] = (Q h) . E[v] / max(|E[v]|, 1e-12) + b[v]`;
            for `'static_small'`, further scales the unit rows by `1 / sqrt(2)`. Cached in the non-persistent buffer
            `output_unit_table` on model creation, `from_pretrained`, and `load_state_dict` (mutating the static table
            buffer in place or loading into `model.model` alone does not refresh `output_unit_table`).
        output_static_model_id (`str`, *optional*):
            Hub repository ID of the separate output static table.
        output_static_model_revision (`str`, *optional*):
            Resolved Git commit hash of `output_static_model_id`.
        output_static_model_sha256 (`str`, *optional*):
            Hex SHA-256 digest of the separate output `model.safetensors` file.
        score_masked_only (`bool`, *optional*, defaults to `False`):
            When `True` and `StaticLMForMaskedLM` runs in training mode with `labels`, apply `transform` and `lm_head`
            only at positions where `labels != -100`, returning `(N, V)` logits instead of `(B, T, V)`. Produces the
            exact same loss while skipping output projections on unmasked tokens. Evaluation mode and calls without
            `labels` still return full `(B, T, V)` logits. Ignored by other model classes.
        classifier_pooling (`str`, *optional*, defaults to `'mean'`):
            Sequence pooling mode for `StaticLMForSequenceClassification`: `'mean'` averages hidden states across
            non-padding tokens, and `'cls'` takes the first token state. Defaults to `'mean'` because causal backbones
            attend leftward only, leaving the first token state independent of the rest of the sequence.
        classifier_dropout (`float`, *optional*, defaults to `0.0`):
            Dropout probability applied to the pooled representation before the linear classifier in
            `StaticLMForSequenceClassification`.
    """

    model_type = 'static_lm'
    sub_configs_defaults: ClassVar[dict[str, SubConfigSpec]] = {
        'text_config': SubConfigSpec(config_class=AutoConfig, model_type='gpt2', init_kwargs=DEFAULT_TEXT_CONFIG)
    }

    text_config: dict | PreTrainedConfig | None = None
    vocab_size: int = 29528
    embedding_size: int = 256
    input_embedding: str = 'learned'
    output_embedding: str = 'learned'
    static_model_id: str | None = None
    static_model_revision: str | None = None
    static_model_sha256: str | None = None
    static_table_random_seed: int | None = None
    static_table_rows: int | None = None
    output_small_size: int = 0
    output_embedding_size: int | None = None
    output_static_unit: bool = False
    output_static_model_id: str | None = None
    output_static_model_revision: str | None = None
    output_static_model_sha256: str | None = None
    score_masked_only: bool = False
    classifier_pooling: str = 'mean'
    classifier_dropout: float = 0.0
    input_proj_init: str = 'random'

    def __post_init__(self, **kwargs: Any) -> None:
        # transformers would keep a retired key as an attribute the model never reads, so that an old config would
        # build a model of default shape (and keep a path of the machine that saved it).
        if retired := sorted(RETIRED_FIELDS.keys() & kwargs.keys()):
            raise ValueError(
                f'{kwargs.get("name_or_path") or "StaticLMConfig"} names retired fields: '
                + '; '.join(f'{name} is retired: use {RETIRED_FIELDS[name]}' for name in retired)
            )
        stated = None
        if isinstance(self.text_config, dict):
            if 'model_type' not in self.text_config:
                raise ValueError(
                    'text_config needs a model_type (for example "gpt2" or "bert") that names the Transformer'
                )
            stated = set(self.text_config)
        super().__post_init__(**kwargs)
        if stated is None:
            return
        text_config = self.get_text_config()
        unstated = {
            name: value
            for name, value in type(text_config)().to_dict().items()
            if _is_dropout_field(name) and name not in stated and value
        }
        if unstated:
            raise ValueError(
                f'text_config leaves out dropout fields whose {text_config.model_type} defaults are not 0: {unstated}. '
                'State each one in text_config (0.0 for no dropout).'
            )

    def validate_static_lm(self) -> None:
        """Validate StaticLM-specific configuration invariants."""
        # The registries hold the modules of modeling_static_lm, which imports this module.
        from staticlms.models.static_lm.modeling_static_lm import (
            INPUT_EMBEDDINGS,
            OUTPUT_EMBEDDINGS,
            TableSlot,
            TableUse,
        )

        for name, registry in (('input_embedding', INPUT_EMBEDDINGS), ('output_embedding', OUTPUT_EMBEDDINGS)):
            if getattr(self, name) not in registry:
                raise ValueError(f'{name} must be one of {sorted(registry)}, got {getattr(self, name)!r}')
        output, spec = self.output_embedding, OUTPUT_EMBEDDINGS[self.output_embedding]
        small = sorted(name for name, s in OUTPUT_EMBEDDINGS.items() if s.small)
        fixed_rows = sorted(name for name, s in OUTPUT_EMBEDDINGS.items() if s.table is TableUse.READ)
        table_rows = sorted(name for name, s in OUTPUT_EMBEDDINGS.items() if s.table is not TableUse.NONE)
        if self.classifier_pooling not in CLASSIFIER_POOLING:
            raise ValueError(
                f'classifier_pooling must be one of {CLASSIFIER_POOLING}, got {self.classifier_pooling!r}'
            )
        if not 0 <= self.classifier_dropout < 1:
            raise ValueError(f'classifier_dropout must be in [0, 1), got {self.classifier_dropout}')
        for name in ('vocab_size', 'embedding_size'):
            if getattr(self, name) < 1:
                raise ValueError(f'{name} must be positive, got {getattr(self, name)}')
        if self.static_table_rows is not None and self.static_table_rows <= self.vocab_size:
            raise ValueError(
                f'static_table_rows records a table cut to its first vocab_size rows, so it must exceed vocab_size '
                f'({self.vocab_size}), got {self.static_table_rows}'
            )
        if spec.small and self.output_small_size < 1:
            raise ValueError(
                f'output_embedding={output} needs output_small_size, the width of its learned table, as a '
                f'positive number, got {self.output_small_size}'
            )
        if not spec.small and self.output_small_size != 0:
            raise ValueError(f'output_small_size applies to output_embedding in {small}, not {output}')
        if self.input_proj_init not in ('random', 'identity'):
            raise ValueError(f'input_proj_init must be random or identity, got {self.input_proj_init}')
        if self.input_proj_init == 'identity' and self.input_embedding not in ('static', 'learned_proj'):
            raise ValueError('input_proj_init=identity requires input_embedding=static or learned_proj')
        if spec.tied and self.input_embedding not in ('learned', 'learned_proj'):
            raise ValueError(
                f'output_embedding={output} scores against the learned input table, so it needs '
                f'input_embedding=learned or learned_proj, not {self.input_embedding}'
            )
        if self.output_static_unit and spec.table is not TableUse.READ:
            raise ValueError(
                f'output_static_unit scales the fixed static rows, which only output_embedding in '
                f'{fixed_rows} scores against, not {output}'
            )
        if self.output_embedding_size is not None:
            if spec.table is TableUse.NONE:
                raise ValueError(
                    f'output_embedding_size names a separate output table, but output_embedding={output} reads '
                    f'no static rows; use one of {table_rows}'
                )
            if self.output_embedding_size < 1:
                raise ValueError(f'output_embedding_size must be positive, got {self.output_embedding_size}')
        elif any(TableSlot.OUTPUT.recorded(self, name) is not None for name in ('id', 'revision', 'sha256')):
            raise ValueError('output_static_model_* record a separate output table, but output_embedding_size is None')
        # transformers keeps unknown fields as attributes, so these would be ignored without a word.
        misplaced = [name for name in TEXT_CONFIG_FIELDS if name in self.__dict__]
        if misplaced:
            raise ValueError(f'{misplaced} describe the Transformer and belong in text_config')


def check_known_keys(config_class: type[PreTrainedConfig], keys: Iterable[str], source: str) -> None:
    """Raise `ValueError` if `keys` contains names absent from `config_class`, suggesting close matches.

    `PreTrainedConfig` attaches unknown keys as attributes without warning, which would leave misspelled fields at
    their defaults. Compares `keys` against `config_class().to_dict()`, and directs backbone fields such as `n_layer`
    toward `text_config` when checking `StaticLMConfig`.

    Args:
        config_class: Target configuration class.
        keys: Field names to check.
        source: Label identifying where `keys` came from in error messages.
    """
    known = config_class().to_dict().keys()
    unknown = sorted(set(keys) - known)
    if not unknown:
        return
    text_fields: set[str] = set()
    if issubclass(config_class, StaticLMConfig):
        text_config = StaticLMConfig().get_text_config()
        text_fields = set(type(text_config)().to_dict()) | set(TEXT_CONFIG_FIELDS)
    hints = []
    for name in unknown:
        if issubclass(config_class, StaticLMConfig) and name in RETIRED_FIELDS:
            hints.append(f'{name} is retired: use {RETIRED_FIELDS[name]}')
        elif name in text_fields:
            hints.append(f'{name} describes the Transformer and belongs in text_config')
        elif close := difflib.get_close_matches(name, known, n=1):
            hints.append(f'{name}: did you mean {close[0]}?')
    message = f'{source} has keys that {config_class.__name__} lacks: {unknown}'
    raise ValueError(f'{message} ({"; ".join(hints)})' if hints else message)
