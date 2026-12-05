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
"""`GPT2Config` fields of the default Transformer that differ from GPT-2's defaults; the others are GPT-2's own (12
layers of width 768 with 12 heads, `gelu_new`, dropout 0.1, 1,024 positions). The static table takes the place of
GPT-2's token table, so the default keeps one row of it and names no BOS or EOS id, which GPT-2 sets to 50,256, a
token the static model's tokenizer need not have."""

CLASSIFIER_POOLING = ('mean', 'cls')
"""The values of `StaticLMConfig.classifier_pooling`."""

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
"""Fields of earlier configs, each with what replaced it: no alias is kept, so a config that names one is refused."""


def _is_dropout_field(name: str) -> bool:
    # GPT-2 names its dropout rates `*_pdrop`; BERT, Llama, ModernBERT and others `*dropout*`.
    return 'dropout' in name or name.endswith('pdrop')


@strict
class StaticLMConfig(PreTrainedConfig):
    """Configuration of `StaticLMModel` and `StaticLMForCausalLM`.

    The Transformer is any transformers model that accepts `inputs_embeds`, described by `text_config`. Its type
    decides whether attention is causal (`gpt2`, `llama`, ...) or bidirectional (`bert`, `modernbert`, ...). The other
    fields describe what StaticLM adds around it. Defaults match the `minishlab/potion-base-8M` table.

    Args:
        text_config (`dict` or `PreTrainedConfig`, *optional*):
            The Transformer's config, or a dict with its `model_type` and fields. `None` gives
            `GPT2Config(**DEFAULT_TEXT_CONFIG)`. A dict without `model_type` is an error, and so is a dict that leaves
            out a dropout field (`*dropout*` or `*_pdrop`) whose default for that `model_type` is not 0: GPT-2 and BERT
            default to dropout 0.1, so their dicts must state each rate (0.0 for none).
        vocab_size (`int`, *optional*, defaults to `29528`):
            Number of rows in the static table and of output classes.
        embedding_size (`int`, *optional*, defaults to `256`):
            Width of the static table.
        input_embedding (`str`, *optional*, defaults to `'learned'`):
            A key of `INPUT_EMBEDDINGS` (`modeling_static_lm`): `learned` (the ordinary language model), or `static`,
            `static_small`, `static_unit`, `small_only`, which read the fixed static rows, a small learned table, or
            both, or `static_init`, which reads a trained copy of the static rows.
        output_embedding (`str`, *optional*, defaults to `'learned'`):
            A key of `OUTPUT_EMBEDDINGS` (`modeling_static_lm`): `learned` (a learned matrix), or a learned map of the
            hidden state scored against the rows its `input_embedding` namesake reads: `static` (the fixed static
            rows), `static_small` (the fixed rows and a small learned table), `static_init` (a trained copy of the
            rows) or `small_only` (a small learned table alone: a learned low-rank output of rank `output_small_size`);
            or `tied`, the learned input table itself with a bias (tied weights; needs `input_embedding='learned'`).
        static_model_id (`str`, *optional*):
            The Hub repository the static table was read from, or `None` when it was read from a local directory, whose
            path is not recorded: a saved config, and the Hub, would otherwise show a path of the machine that built
            the model. A record only, like `static_model_revision`, `static_model_sha256`, `static_table_random_seed`
            and the `output_static_model_*` fields: loading a saved model reads the table from its weights.
            `from_model2vec` (and so `staticlm train`) sets them.
        static_model_revision (`str`, *optional*):
            The commit of `static_model_id` the table was read at: the requested branch or tag resolved, so that the
            record pins the table. `None` for a local directory.
        static_model_sha256 (`str`, *optional*):
            SHA-256 of the `model.safetensors` the table was read from, the digest the Hub shows for the file. It
            identifies a table read from a local directory.
        static_table_random_seed (`int`, *optional*):
            The seed of the random-table control: the static table is standard normal noise of the read table's shape
            (after a cut to `vocab_size` rows, see `static_table_rows`) (see `load_static_table`), not the read rows.
        static_table_rows (`int`, *optional*):
            The rows of the read table when the model holds only its first `vocab_size`: the model was trained with a
            tokenizer whose tokens are the first `vocab_size` of the table's own (`from_model2vec`'s
            `tokenizer_name_or_path`). `None` when the model holds every row. A record only.
        output_small_size (`int`, *optional*, defaults to `0`):
            Width of the small learned output table of `static_small` and `small_only`. Required by those two, 0 for
            the others.
        output_embedding_size (`int`, *optional*):
            Width of a separate static table for the output. `None` (the default) scores against the input's table.
            Only for the output layers that use static rows: `static` and `static_small` read it, held as the buffer
            `output_static_table` beside the input's `static_table`, and `static_init` copies its rows when the model
            is built.
        output_static_unit (`bool`, *optional*, defaults to `False`):
            Score against the fixed static rows scaled to length 1 (the rows the input `static_unit` reads) instead of
            the stored rows. For `static`, `logits[v] = (Q h) . E[v] / max(|E[v]|, 1e-12) + b[v]`, with the learned map
            `Q` (`lm_head.proj`) and the bias `b` (`lm_head.bias`); `static_small` then scales these rows by
            `1 / sqrt(2)` as it does the stored ones. Only for the output layers that score against the fixed rows
            (`static`, `static_small`). The head models scale the rows when they are built, loaded with
            `from_pretrained` or given weights with `load_state_dict`, and hold them as the buffer `output_unit_table`,
            which is not saved. Changing a table in place, or loading weights into the body `model.model` alone, leaves
            the scaled rows as they were.
        output_static_model_id (`str`, *optional*):
            `static_model_id` of the separate output table.
        output_static_model_revision (`str`, *optional*):
            `static_model_revision` of the separate output table.
        output_static_model_sha256 (`str`, *optional*):
            `static_model_sha256` of the separate output table.
        score_masked_only (`bool`, *optional*, defaults to `False`):
            `StaticLMForMaskedLM` in training mode with `labels` runs its transform and output layer on the masked
            positions alone (the labels that are not -100) and returns their `(N, V)` logits, in place of
            `(B, T, V)`. The loss is the same, and a training step skips the output layer at the positions the loss
            ignores (85% of them at `mlm_probability` 0.15). In eval mode, or without `labels`, every position is
            scored, so evaluation and `Trainer.predict` see the usual `(B, T, V)` logits. The other models ignore it.
        classifier_pooling (`str`, *optional*, defaults to `'mean'`):
            How `StaticLMForSequenceClassification` reads a text from the hidden states: `mean` over the tokens that
            are not padding, or `cls`, the first token's (`[CLS]` in a BERT tokenizer's output). `mean` rather than
            ModernBERT's `cls`, because in the default Transformer, which is causal, the first token has seen only
            itself.
        classifier_dropout (`float`, *optional*, defaults to `0.0`):
            Dropout on the pooled state before the classifier of `StaticLMForSequenceClassification`.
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

    def validate_staticlm(self) -> None:
        """Reject values the model cannot be built from."""
        # The registries hold the modules of modeling_static_lm, which imports this module.
        from staticlm.models.static_lm.modeling_static_lm import (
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
        if spec.tied and self.input_embedding != 'learned':
            raise ValueError(
                f'output_embedding={output} scores against the learned input table, so it needs '
                f'input_embedding=learned, not {self.input_embedding}'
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
    """Raise `ValueError` if a key is not a field of `config_class`, naming a close field when there is one.

    transformers keeps any key as an attribute, so a misspelled field would silently keep its default. The fields are
    those `config_class().to_dict()` holds. For `StaticLMConfig`, a field of the default Transformer (`n_layer`,
    say) is pointed to `text_config`.

    Args:
        config_class: The config class the keys are meant for.
        keys: The keys given.
        source: What gave the keys, for the message.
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
