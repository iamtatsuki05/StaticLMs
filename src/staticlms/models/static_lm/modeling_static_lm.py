import copy
import inspect
import logging
import os
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum, StrEnum
from functools import cached_property, partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Literal, NamedTuple, Self, cast

import torch
import torch.nn.functional as F
import transformers
from huggingface_hub import HfApi
from torch import nn
from transformers import (
    AttentionInterface,
    AutoModel,
    AutoTokenizer,
    GenerationMixin,
    PreTrainedConfig,
    PreTrainedModel,
    PreTrainedTokenizerFast,
)
from transformers import initialization as init
from transformers.cache_utils import Cache, DynamicCache
from transformers.integrations.sdpa_attention import sdpa_attention_forward
from transformers.masking_utils import AttentionMaskInterface, sdpa_mask
from transformers.modeling_outputs import (
    BaseModelOutputWithPast,
    CausalLMOutputWithPast,
    MaskedLMOutput,
    SequenceClassifierOutput,
)
from transformers.models.auto.auto_factory import _get_model_class
from transformers.models.auto.modeling_auto import MODEL_MAPPING
from transformers.trainer_utils import PREFIX_CHECKPOINT_DIR
from transformers.utils import is_flash_attn_2_available

from staticlms.model_card import write_model_card
from staticlms.models.static_lm.configuration_static_lm import StaticLMConfig, check_known_keys
from staticlms.static_table import read_static_table, static_model_file, static_table_rows

if TYPE_CHECKING:
    from model2vec import StaticModel

logger = logging.getLogger(__name__)

EXPORT_ROWS = 4096
"""Batch size of token IDs evaluated per input-embedding call in `to_static_model` to bound peak memory."""

SMALL_EMBEDDING_DIM = 64
"""Width of the small trainable input embedding table in `static_small` and `small_only`."""


class TableUse(StrEnum):
    """How an input or output embedding mode uses its static embedding table.

    Models register, freeze, and save static table buffers only for modes with `TableUse.READ`.
    """

    READ = 'read'
    """Read frozen rows from the static table buffer during `forward` and save the buffer in checkpoints."""
    INIT = 'init'
    """Copy the static table into a trainable `rows_table` parameter at initialization without keeping the buffer."""
    NONE = 'none'
    """Ignore the static table."""


class TableSlot(Enum):
    """Static table slot in `StaticLMConfig`: the primary input table or a separate output table."""

    INPUT = ''
    OUTPUT = 'output_'

    @property
    def buffer_name(self) -> str:
        """Buffer name (`static_table` or `output_static_table`)."""
        return f'{self.value}static_table'

    def width(self, config: PreTrainedConfig) -> int:
        """Column width configured for this slot (`embedding_size` or `output_embedding_size`)."""
        return cast(int, getattr(config, f'{self.value}embedding_size'))

    def field(self, name: Literal['id', 'revision', 'sha256']) -> str:
        """Provenance field name on `StaticLMConfig` for this slot."""
        return f'{self.value}static_model_{name}'

    def recorded(self, config: PreTrainedConfig, name: Literal['id', 'revision', 'sha256']) -> str | None:
        """Read the provenance field `name` for this slot from `config`."""
        return cast(str | None, getattr(config, self.field(name)))


@dataclass(frozen=True)
class TablePlan:
    """Static table storage and lookup plan resolved from `StaticLMConfig` and the embedding registries.

    Args:
        input (`TableUse`):
            How `config.input_embedding` uses the input static table.
        output (`TableUse`):
            How `config.output_embedding` uses the output static table.
        separate_output (`bool`):
            Whether `config.output_embedding_size` configures a dedicated output static table.
    """

    input: TableUse
    output: TableUse
    separate_output: bool

    @classmethod
    def of(cls, config: StaticLMConfig) -> Self:
        return cls(
            INPUT_EMBEDDINGS[config.input_embedding].table,
            OUTPUT_EMBEDDINGS[config.output_embedding].table,
            config.output_embedding_size is not None,
        )

    @property
    def body_holds_table(self) -> bool:
        """Whether `StaticLMModel` stores `static_table` (for input lookup, or shared output lookup without a separate
        output table so `AutoModel` can load head checkpoints)."""
        return self.input is TableUse.READ or (self.output is TableUse.READ and not self.separate_output)

    @property
    def head_holds_output_table(self) -> bool:
        """Whether `StaticLMHeadModel` stores a dedicated `output_static_table` buffer."""
        return self.separate_output and self.output is TableUse.READ

    @property
    def output_slot(self) -> TableSlot:
        """Slot (`OUTPUT` or `INPUT`) from which the output layer reads or initializes static rows."""
        return TableSlot.OUTPUT if self.separate_output else TableSlot.INPUT

    @property
    def input_table_used(self) -> bool:
        """Whether the input static table is read or copied by either the input or output layer."""
        return self.input is not TableUse.NONE or (self.output is not TableUse.NONE and not self.separate_output)


@dataclass(frozen=True)
class InputSpec:
    """Specification of an input embedding mode in `INPUT_EMBEDDINGS`.

    Args:
        table (`TableUse`):
            How the mode uses `static_table`.
        build (`Callable[[int, int, int], nn.Module]`):
            Factory `(vocab_size, embedding_size, hidden_size) -> nn.Module`. The module's `forward(input_ids, table)`
            maps `(B, T)` token IDs to `(B, T, H)` `inputs_embeds`, receiving the `(V, D)` static table when
            `table is TableUse.READ` and `None` otherwise.
    """

    table: TableUse
    build: Callable[[int, int, int], nn.Module]


@dataclass(frozen=True)
class OutputSpec:
    """Specification of an output layer mode in `OUTPUT_EMBEDDINGS`.

    Args:
        table (`TableUse`):
            How the mode uses the output static table (`output_static_table` when `config.output_embedding_size` is
            set, or `static_table` otherwise).
        small (`bool`):
            Whether the mode includes a trainable table of width `config.output_small_size`.
        build (`Callable[[int, int, int, int], nn.Module]`):
            Factory `(vocab_size, embedding_size, hidden_size, small_size) -> nn.Module`, where `embedding_size` is the
            output table width. The module's `forward(hidden, table)` maps `(B, T, H)` hidden states to `(B, T, V)`
            logits, receiving the `(V, D)` static table when `table is TableUse.READ`, the `(V, H)` learned input
            matrix when `tied` is `True`, and `None` otherwise.
        tied (`bool`, *optional*, defaults to `False`):
            Whether the mode shares the trainable embedding matrix of `input_embedding='learned'`.
    """

    table: TableUse
    small: bool
    build: Callable[[int, int, int, int], nn.Module]
    tied: bool = False


class LearnedInput(nn.Module):
    """A learned table with one row per token: the ordinary language model input."""

    def __init__(self, vocab_size: int, embedding_size: int, hidden_size: int) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, hidden_size)

    def forward(self, input_ids: torch.Tensor, static_table: torch.Tensor | None) -> torch.Tensor:
        """Look up each token.

        Args:
            input_ids: `(B, T)` token ids.
            static_table: Unused.

        Returns:
            `(B, T, H)` inputs.
        """
        return self.embedding(input_ids)


class ProjectedLearnedInput(LearnedInput):
    """Project the learned input rows while keeping the raw table available for output tying."""

    def __init__(self, vocab_size: int, embedding_size: int, hidden_size: int) -> None:
        super().__init__(vocab_size, embedding_size, hidden_size)
        self.proj = nn.Linear(hidden_size, hidden_size)

    def forward(self, input_ids: torch.Tensor, static_table: torch.Tensor | None) -> torch.Tensor:
        """Return projected token vectors."""
        return self.proj(super().forward(input_ids, static_table))


class StaticDirectInput(nn.Module):
    """Read frozen rows at their stored scale without a projection."""

    def __init__(self, vocab_size: int, embedding_size: int, hidden_size: int) -> None:
        super().__init__()
        # Consume the same random draws as the projected model up through post_init, then discard this layer.
        self.proj = nn.Linear(embedding_size, hidden_size)

    def forward(self, input_ids: torch.Tensor, static_table: torch.Tensor | None) -> torch.Tensor:
        """Return the selected rows."""
        assert static_table is not None
        return static_table[input_ids]


class ProjectedInput(nn.Module):
    """Static rows, a small learned table, or both, projected to the model width.

    The static rows stay fixed: they are read from the model's frozen table. With `trainable_rows` the module
    reads its own copy of the table instead, which the model fills from the table when it is built, and trains it.

    Args:
        vocab_size: Rows of the static table.
        embedding_size: Width of the static table.
        hidden_size: Model width.
        rows: `scaled` uses the static rows as stored (median row norm 1), `unit` scales each row to length 1,
            `None` uses no static rows.
        small: Also read a learned table of width `SMALL_EMBEDDING_DIM`.
        trainable_rows: Read a trained copy of the static rows, `rows_table`.
    """

    def __init__(
        self,
        vocab_size: int,
        embedding_size: int,
        hidden_size: int,
        rows: Literal['scaled', 'unit'] | None,
        small: bool,
        trainable_rows: bool = False,
    ) -> None:
        super().__init__()
        self.rows = rows
        self.rows_table = nn.Parameter(torch.zeros(vocab_size, embedding_size)) if trainable_rows else None
        self.small = nn.Embedding(vocab_size, SMALL_EMBEDDING_DIM) if small else None
        width = (embedding_size if rows is not None else 0) + (SMALL_EMBEDDING_DIM if small else 0)
        self.proj = nn.Linear(width, hidden_size)

    def forward(self, input_ids: torch.Tensor, static_table: torch.Tensor | None) -> torch.Tensor:
        """Concatenate the chosen parts and project them.

        Args:
            input_ids: `(B, T)` token ids.
            static_table: `(V, D)` static table, for the fixed rows.

        Returns:
            `(B, T, H)` inputs.
        """
        parts = []
        if self.rows is not None:
            table = static_table if self.rows_table is None else self.rows_table
            assert table is not None
            rows = table[input_ids]
            rows = F.normalize(rows, dim=-1) if self.rows == 'unit' else rows
            # DeepSpeed's bf16 and fp16 cast the parameters and leave the frozen table, a buffer, in float32.
            parts.append(rows.to(self.proj.weight.dtype))
        if self.small is not None:
            parts.append(self.small(input_ids))
        return self.proj(torch.cat(parts, dim=-1))


class OutputCost(NamedTuple):
    """Parameter counts and per-token compute of an output layer.

    Attributes:
        trained: Trainable parameters in the output layer.
        frozen: Elements in the frozen static table scored against (including when shared with the input layer).
        macs_per_token: Multiply-accumulates per token position (hidden-state projection plus inner products over the
            vocabulary, excluding bias additions).
    """

    trained: int
    frozen: int
    macs_per_token: int


class LearnedOutput(nn.Linear):
    """A learned matrix and bias: the ordinary language model output."""

    def __init__(self, vocab_size: int, embedding_size: int, hidden_size: int, small_size: int = 0) -> None:
        super().__init__(hidden_size, vocab_size)

    def forward(self, hidden: torch.Tensor, static_table: torch.Tensor | None) -> torch.Tensor:  # type: ignore[override]
        """`(B, T, V)` logits of the hidden states `(B, T, H)`. `static_table` is unused."""
        return super().forward(hidden)

    def cost(self) -> OutputCost:
        """Parameters and per-token multiply-accumulates; see `OutputCost`."""
        return OutputCost(self.weight.numel() + self.out_features, 0, self.weight.numel())


class TiedOutput(nn.Module):
    """The input's learned table as the output matrix, and a learned bias: `logits = W h + b`, where `W` is
    `model.input_embedding.embedding.weight` (tied weights). The layer holds `b` alone, so the model trains, saves
    and updates one `V x H` table for both layers."""

    def __init__(self, vocab_size: int, embedding_size: int, hidden_size: int, small_size: int = 0) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.bias = nn.Parameter(torch.zeros(vocab_size))

    def forward(self, hidden: torch.Tensor, table: torch.Tensor | None) -> torch.Tensor:
        """`(B, T, V)` logits of the hidden states `(B, T, H)` against `table`, the input's `(V, H)` learned table."""
        assert table is not None
        return F.linear(hidden, table, self.bias)

    def cost(self) -> OutputCost:
        """Parameters and per-token multiply-accumulates; see `OutputCost`. The table is the input's, so only the
        bias is the output layer's own."""
        return OutputCost(self.bias.numel(), 0, self.hidden_size * self.bias.numel())


class ProjectedOutput(nn.Module):
    """Scores against static rows, a small learned table, or both: `logits = [E | S] P h + b`.

    `E` `(V, D)` are the static rows of the output table, fixed (read from the model) or, with `trainable_rows`, a
    trained copy filled from them when the model is built. `S` `(V, small_size)` is a learned table. `P` maps the
    model width to the width of the rows, `D + small_size`, and `b` is a per-token bias. `[E | S] z` is computed as
    `E z_E + S z_S`, so no `(V, D + small_size)` table is built at every step, and the second product is added in
    place, so the sum takes no third `(B, T, V)` tensor.

    Every row a mode scores against has expected length 1 at initialization, the median row length of the static
    table, so the logits start at the same scale whatever rows a mode reads. With both parts (`static_small`), each
    part of a row carries half of that: the static part is scaled by `row_scale` = `1 / sqrt(2)` in `forward`, and the
    model's `_init_weights` (`StaticLMHeadModel`) draws `S` with standard deviation `row_scale / sqrt(small_size)`.

    Args:
        vocab_size: Rows of the output table.
        embedding_size: Width of the output table.
        hidden_size: Model width.
        small_size: Width of the learned table `S`; 0 for none.
        rows: Score against the static rows.
        trainable_rows: Read a trained copy of the static rows, `rows_table`.
    """

    def __init__(
        self,
        vocab_size: int,
        embedding_size: int,
        hidden_size: int,
        small_size: int = 0,
        rows: bool = True,
        trainable_rows: bool = False,
    ) -> None:
        super().__init__()
        self.rows = rows
        self.proj = nn.Linear(hidden_size, (embedding_size if rows else 0) + small_size)
        self.bias = nn.Parameter(torch.zeros(vocab_size))
        self.rows_table = nn.Parameter(torch.empty(vocab_size, embedding_size)) if trainable_rows else None
        self.small = nn.Parameter(torch.empty(vocab_size, small_size)) if small_size else None
        self.row_scale = 2**-0.5 if rows and small_size else 1.0

    def forward(self, hidden: torch.Tensor, static_table: torch.Tensor | None) -> torch.Tensor:
        """Project the states to the width of the rows and take inner products with every row.

        Args:
            hidden: `(B, T, H)` final hidden states.
            static_table: `(V, D)` output table, for the fixed rows.

        Returns:
            `(B, T, V)` logits.
        """
        z = self.proj(hidden)
        if not self.rows:
            assert self.small is not None
            return F.linear(z, self.small, self.bias)
        if self.rows_table is None:
            assert static_table is not None
            # DeepSpeed's bf16 and fp16 cast the parameters and leave the frozen table, a buffer, in float32.
            rows = static_table.to(z.dtype)
        else:
            rows = self.rows_table
        if self.small is None:
            return F.linear(z, rows, self.bias)
        z_rows, z_small = z.split([rows.shape[1], self.small.shape[1]], dim=-1)
        # Scaling the (B, T, D) states instead of the (V, D) rows keeps the frozen table intact at D ops per token.
        logits = F.linear(z_rows * self.row_scale, rows, self.bias)
        logits += F.linear(z_small, self.small)
        return logits

    def cost(self) -> OutputCost:
        """Parameters and per-token multiply-accumulates; see `OutputCost`."""
        trained = sum(p.numel() for p in self.parameters() if p.requires_grad)
        width, vocab_size = self.proj.out_features, self.bias.numel()
        small_size = 0 if self.small is None else self.small.shape[1]
        frozen = vocab_size * (width - small_size) if self.rows and self.rows_table is None else 0
        return OutputCost(trained, frozen, self.proj.weight.numel() + width * vocab_size)


INPUT_EMBEDDINGS: dict[str, InputSpec] = {
    'learned': InputSpec(TableUse.NONE, LearnedInput),
    'learned_proj': InputSpec(TableUse.NONE, ProjectedLearnedInput),
    'static_direct': InputSpec(TableUse.READ, StaticDirectInput),
    'static': InputSpec(TableUse.READ, partial(ProjectedInput, rows='scaled', small=False)),
    'static_small': InputSpec(TableUse.READ, partial(ProjectedInput, rows='scaled', small=True)),
    'static_unit': InputSpec(TableUse.READ, partial(ProjectedInput, rows='unit', small=False)),
    'static_init': InputSpec(TableUse.INIT, partial(ProjectedInput, rows='scaled', small=False, trainable_rows=True)),
    'small_only': InputSpec(TableUse.NONE, partial(ProjectedInput, rows=None, small=True)),
}
"""Registry mapping `StaticLMConfig.input_embedding` names to `InputSpec` definitions."""

OUTPUT_EMBEDDINGS: dict[str, OutputSpec] = {
    'learned': OutputSpec(TableUse.NONE, small=False, build=LearnedOutput),
    'static': OutputSpec(TableUse.READ, small=False, build=ProjectedOutput),
    'static_small': OutputSpec(TableUse.READ, small=True, build=ProjectedOutput),
    'static_init': OutputSpec(TableUse.INIT, small=False, build=partial(ProjectedOutput, trainable_rows=True)),
    'small_only': OutputSpec(TableUse.NONE, small=True, build=partial(ProjectedOutput, rows=False)),
    'tied': OutputSpec(TableUse.NONE, small=False, build=TiedOutput, tied=True),
}
"""Registry mapping `StaticLMConfig.output_embedding` names to `OutputSpec` definitions."""

BODY_LAYER_KINDS: dict[str, str] = {}
"""Maps `text_config.model_type` to the config attribute listing per-layer block kinds when not `layer_types`."""


def check_table_shape(config: PreTrainedConfig, static_table: torch.Tensor | None, slot: TableSlot) -> torch.Tensor:
    """`static_table` in the default dtype, after checking its shape against the config.

    Args:
        config: A config with `vocab_size` and the width of `slot`.
        static_table: `(vocab_size, width)` preprocessed table. `None` gives an all-zero table, for a model whose
            weights are loaded afterwards.
        slot: The table `static_table` is.

    Raises:
        ValueError: The table has another shape.
    """
    expected = (config.vocab_size, slot.width(config))
    if static_table is None:
        static_table = torch.zeros(expected)
    elif tuple(static_table.shape) != expected:
        raise ValueError(f'{slot.buffer_name} has shape {tuple(static_table.shape)}, config expects {expected}')
    # In the default dtype like every parameter: from_pretrained builds the model with its `dtype` as the default.
    return static_table.to(torch.get_default_dtype())


def missing_table_error(cls: type[PreTrainedModel], loading_info: dict[str, Any]) -> ValueError | None:
    """The error for a checkpoint that lacks a static table, or holds it in another shape, or `None`.

    transformers reports such a table as newly initialized, but a static table is read, not trained, so it would
    stay all zero. A table of another shape is left out like a missing one under `ignore_mismatched_sizes`.

    Args:
        cls: The model class loaded.
        loading_info: `output_loading_info` of `from_pretrained`.
    """
    missing = sorted(key for key in loading_info['missing_keys'] if key.endswith('static_table'))
    mismatched = sorted(key for key, *_ in loading_info['mismatched_keys'] if key.endswith('static_table'))
    if not (missing or mismatched):
        return None
    lacking = []
    if missing:
        lacking.append(f'{missing}')
    if mismatched:
        lacking.append(f'{mismatched} of the shape the config states')
    message = (
        f'the checkpoint has no {" and no ".join(lacking)}: these static tables of {cls.__name__} would stay all zero.'
    )
    if TableSlot.OUTPUT.buffer_name in missing:
        message += (
            ' A checkpoint saved from the body alone (`model.model.save_pretrained`) has no separate output '
            'table: load one saved with save_pretrained of the whole model, or build the model with its '
            f'tables ({cls.__name__}(config, static_table, output_static_table=...)) and load the body weights '
            'into `model.model`.'
        )
    return ValueError(message)


def _check_same_token_ids(models: tuple[tuple[str | Path, str | None], tuple[str | Path, str | None]]) -> None:
    """Raise `ValueError` unless the tokenizers of two model2vec models, each `(name or path, revision)`, give every
    token the same id."""
    vocabularies = [AutoTokenizer.from_pretrained(name, revision=revision).get_vocab() for name, revision in models]
    differing = sorted(
        t for t in vocabularies[0].keys() | vocabularies[1].keys() if len({v.get(t) for v in vocabularies}) > 1
    )
    if differing:
        raise ValueError(
            f'the tokenizers of {models[0][0]} and {models[1][0]} give {len(differing)} tokens different ids, for '
            f'example {differing[:5]}'
        )


def _tokens_by_id(name: str | Path, revision: str | None) -> list[str]:
    """The tokens of a tokenizer in the order of their ids."""
    vocabulary = AutoTokenizer.from_pretrained(name, revision=revision).get_vocab()
    tokens = sorted(vocabulary, key=vocabulary.__getitem__)
    if [vocabulary[token] for token in tokens] != list(range(len(tokens))):
        raise ValueError(f'the tokenizer of {name} does not number its {len(tokens)} tokens 0 to {len(tokens) - 1}')
    return tokens


def _rows_for_tokenizer(
    table_model: tuple[str | Path, str | None], tokenizer_model: tuple[str | Path, str | None], rows: int
) -> int | None:
    """The rows of a table of `rows` rows from `table_model` (its path and resolved revision) that a model trained
    with the tokenizer of `tokenizer_model` holds: `None` (all) when the tokenizer has one token per row, its first
    `len(tokenizer)` when the table has more.

    Raises:
        ValueError: The table has fewer rows than the tokenizer has tokens, or the table's own tokenizer differs from
            it in one of those tokens or their ids.
    """
    tokens, table_tokens = _tokens_by_id(*tokenizer_model), _tokens_by_id(*table_model)
    if rows < len(tokens):
        raise ValueError(
            f'{table_model[0]} has {rows} rows, fewer than the {len(tokens)} tokens of the tokenizer of '
            f'{tokenizer_model[0]}'
        )
    theirs: list[str | None] = [*table_tokens, *[None] * (len(tokens) - len(table_tokens))]
    differing = [i for i, token in enumerate(tokens) if theirs[i] != token]
    if differing:
        first = differing[0]
        raise ValueError(
            f'the first {len(tokens)} tokens of the tokenizer of {tokenizer_model[0]} must be those of '
            f'{table_model[0]}, id for id, to cut its table to them; id {first} is {tokens[first]!r} there and '
            f'{theirs[first]!r} here ({len(differing)} ids differ)'
        )
    return len(tokens) if rows > len(tokens) else None


def _read_output_table(
    config: StaticLMConfig,
    vocab_size: int,
    input_model: tuple[str | Path, str | None],
    output_model_name_or_path: str | Path,
    output_revision: str | None,
) -> torch.Tensor:
    """The separate output table of `from_model2vec`, checked against the input's vocabulary (`vocab_size` rows read
    from `input_model`, its path and resolved revision) and recorded in `config`."""
    output_source = static_model_file(output_model_name_or_path, output_revision)
    output_table = read_static_table(output_source.path)
    if len(output_table) != vocab_size:
        raise ValueError(
            f'{output_model_name_or_path} has {len(output_table)} rows, but {input_model[0]} has {vocab_size}; the two '
            'tables must share one vocabulary'
        )
    _check_same_token_ids((input_model, (output_model_name_or_path, output_source.revision)))
    width = output_table.shape[1]
    if config.output_embedding_size not in (None, width):
        raise ValueError(
            f'{output_model_name_or_path} has width {width}, but the model config states '
            f'output_embedding_size={config.output_embedding_size}'
        )
    config.output_embedding_size = width
    output_source.record(config, TableSlot.OUTPUT)
    return output_table


def _fill_trained_rows(module: nn.Module, table: torch.Tensor) -> None:
    """Fill the trained copy of the rows, `module.rows_table`, of a `TableUse.INIT` mode from `table`."""
    with torch.no_grad():
        module.get_parameter('rows_table').copy_(table)


FULL_BLOCK_SDPA = 'staticlms_sdpa'
"""The attention implementation `StaticLMModel` gives a Transformer that asks for `sdpa`: transformers' SDPA attention
and SDPA mask, except that a forward over full blocks passes no mask, so that SDPA's `is_causal` reaches its flash
kernel. Under `torch.compile`, transformers builds a causal mask even for a batch without padding: it cannot read the
positions it makes itself to rule out packed sequences. With a mask, SDPA runs its memory-efficient kernel instead."""

FLASH_ATTENTION_2 = 'flash_attention_2'
ATTENTION_IMPLEMENTATIONS = ('eager', 'sdpa', FLASH_ATTENTION_2)
"""The `attn_implementation` values StaticLM models take. `sdpa` over a Transformer without windowed attention runs
as `FULL_BLOCK_SDPA`; `flash_attention_2` needs the `flash-attn` package."""
FLASH_ATTN_INSTALL = (
    "pip install 'staticlms[flash-attn]' --no-build-isolation, which compiles flash-attn against the installed torch "
    'and CUDA (it needs nvcc and can take hours)'
)


def _check_flash_attention_2(config: PreTrainedConfig) -> None:
    """Refuse `flash_attention_2` for a Transformer whose class does not support it, or without the package."""
    text_config = config.get_text_config()
    if text_config is not config:
        body = _get_model_class(text_config, MODEL_MAPPING)
        if not getattr(body, '_supports_flash_attn', False):
            raise ValueError(
                f"attn_implementation='flash_attention_2' is not supported by the {text_config.model_type} "
                f'Transformer ({body.__name__}) in transformers {transformers.__version__}; use sdpa'
            )
    if not is_flash_attn_2_available():
        raise ImportError(
            "attn_implementation='flash_attention_2' needs the flash-attn package (FlashAttention 2) built for this "
            f'torch and CUDA, and a CUDA GPU: {FLASH_ATTN_INSTALL}. Without it, sdpa runs FlashAttention 2 kernels '
            "that PyTorch ships (see the training guide's Attention kernel section)"
        )


OWN_CACHE_MODEL_TYPES = frozenset({'minimax', 'reformer', 'rwkv', 'xlnet', 'xlstm'})
"""Transformers that keep their state in a cache class of their own: `generate` builds a `DynamicCache`, which they
cannot use. transformers 5.26 excludes the same models in `GenerationMixin._supports_default_dynamic_cache`, there
by substrings of the class name (MiniMax M2 and M3, other model types, take a `DynamicCache`)."""

FULL_BLOCK_LAYER_TYPES = frozenset({'full_attention', 'conv'})
"""Layer types for which a full block needs no mask: full attention, and LFM2's convolutions, which call no attention.
A Transformer with other `layer_types`, or with a `sliding_window`, keeps the mask."""


def _full_block_sdpa(
    module: nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    *,
    full_block: bool = False,
    **kwargs: Any,
) -> tuple[torch.Tensor, None]:
    return sdpa_attention_forward(module, query, key, value, None if full_block else attention_mask, **kwargs)


AttentionInterface.register(FULL_BLOCK_SDPA, _full_block_sdpa)
AttentionMaskInterface.register(FULL_BLOCK_SDPA, sdpa_mask)


def _uses_attention_functions(text_model: nn.Module) -> bool:
    for cls in type(text_model).__mro__:
        if cls.__module__.startswith('transformers.models.') and issubclass(cls, PreTrainedModel):
            return bool(cls._can_set_attn_implementation())
    return False


def _has_sliding_window(text_config: Any) -> bool:
    return getattr(text_config, 'sliding_window', None) is not None and not isinstance(
        getattr(type(text_config), 'sliding_window', None), property
    )


def _full_blocks_need_no_mask(text_config: Any) -> bool:
    layer_types = getattr(text_config, 'layer_types', None)
    if layer_types is not None and not set(layer_types) <= FULL_BLOCK_LAYER_TYPES:
        return False
    return not _has_sliding_window(text_config)


def _requested_attn_names(attn_implementation: str | dict[str, Any] | None) -> set[str | None]:
    if isinstance(attn_implementation, dict):
        return {name for value in attn_implementation.values() for name in _requested_attn_names(value)}
    return {attn_implementation}


def _validate_attn_implementation(
    config: PreTrainedConfig, attn_implementation: str | dict[str, Any] | None, *, include_text_config: bool
) -> None:
    requested = _requested_attn_names(attn_implementation)
    text = config.get_text_config()
    if include_text_config and text is not config:
        requested.add(text._attn_implementation)
    for name in requested:
        if name not in (None, FULL_BLOCK_SDPA, *ATTENTION_IMPLEMENTATIONS):
            raise ValueError(f'attn_implementation must be one of {list(ATTENTION_IMPLEMENTATIONS)}, got {name!r}')
    if FLASH_ATTENTION_2 in requested:
        _check_flash_attention_2(config)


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


class StaticLMPreTrainedModel(PreTrainedModel):
    """Base class for `StaticLMModel` and its task-specific head models.

    Head models store a `StaticLMModel` under `self.model`, so `StaticLMModel.from_pretrained` can load checkpoints
    saved from any head. Backbone layers keep their native `transformers` initialization while StaticLM projection and
    head layers use standard `PreTrainedModel` initialization. Static tables used in `TableUse.READ` modes are stored
    as persistent buffers ending in `static_table`: saved in checkpoints, frozen during training, and excluded from
    `num_parameters()`.
    """

    config_class = StaticLMConfig
    base_model_prefix = 'model'
    _input_embed_layer = 'input_embedding'
    supports_gradient_checkpointing = True
    # Lets `attn_implementation` 'eager', 'sdpa' or 'flash_attention_2' reach the Transformer; flex attention and
    # Hub kernels are refused until they have been checked.
    _supports_sdpa = True
    _supports_flash_attn = True
    card_pipeline_tag: ClassVar[str]
    """Hugging Face Hub `pipeline_tag` written into the generated model card."""
    components: ClassVar[dict[str, tuple[str, ...]]]
    """Top-level parameter component map (`input`, `body`, `output` or `classifier`) for `learning_rate_multipliers`.
    Every trainable parameter belongs to one top-level component (tied output weights belong to `input`)."""

    def _check_and_adjust_attn_implementation(
        self, attn_implementation: str | None, is_init_check: bool = False, allow_all_kernels: bool = False
    ) -> str:
        """Validate `attn_implementation` against `'eager'`, `'sdpa'`, and `'flash_attention_2'`.

        `flash_attention_2` needs a Transformer whose `transformers` class supports it and the `flash-attn` package;
        it is never silently replaced (`transformers` would take a Hub kernel instead).
        """
        _validate_attn_implementation(self.config, attn_implementation, include_text_config=is_init_check)
        return super()._check_and_adjust_attn_implementation(attn_implementation, is_init_check, allow_all_kernels)

    def set_attn_implementation(
        self, attn_implementation: str | dict[str, Any], allow_all_kernels: bool = False
    ) -> None:
        _validate_attn_implementation(self.config, attn_implementation, include_text_config=False)
        super().set_attn_implementation(attn_implementation, allow_all_kernels=allow_all_kernels)
        body = self if isinstance(self, StaticLMModel) else getattr(self, 'model', None)
        if isinstance(body, StaticLMModel):
            body._apply_full_block_sdpa()

    def __init__(self, config: StaticLMConfig, *args: Any, **kwargs: Any) -> None:
        super().__init__(config, *args, **kwargs)
        # The tags transformers adds to a card when it pushes; a list per model, since push_to_hub appends to it.
        self.model_tags = ['staticlms']

    def component_modules(self) -> dict[str, tuple[str, ...]]:
        """Return named parameter components for `learning_rate_multipliers`, including `body.<kind>` subcomponents.

        When the backbone config defines per-layer block kinds (`layer_types`, `text_model.layer_kinds_attr`, or the
        field registered in `BODY_LAYER_KINDS`), adds `body.<kind>` entries (such as `body.conv` and
        `body.full_attention` on LFM2, or `body.rwkv7` on `mixer_body`) covering each layer block's norms,
        mixer/attention, and feed-forward modules. Backbone parameters outside `layers` (such as the final norm)
        remain under `body`.
        """
        modules: dict[str, tuple[str, ...]] = {}
        for name, paths in self.components.items():
            modules[name] = paths
            if name == 'body':
                [body] = paths
                text_model = self.get_submodule(body)
                text_config = self.config.get_text_config()
                kinds_attr = (
                    BODY_LAYER_KINDS.get(text_config.model_type)
                    or getattr(text_model, 'layer_kinds_attr', None)
                    or 'layer_types'
                )
                kinds = getattr(text_config, kinds_attr, None)
                layers = getattr(text_model, 'layers', None)
                if isinstance(kinds, list) and isinstance(layers, nn.ModuleList) and len(kinds) == len(layers):
                    for kind in dict.fromkeys(kinds):
                        modules[f'body.{kind}'] = tuple(
                            f'{body}.layers.{i}' for i, other in enumerate(kinds) if other == kind
                        )
        return modules

    def save_pretrained(
        self,
        save_directory: str | os.PathLike[str],
        is_main_process: bool = True,
        state_dict: dict[str, torch.Tensor] | None = None,
        push_to_hub: bool = False,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        """Save model weights and configuration to `save_directory`, and write a StaticLMs `README.md` model card.

        When `push_to_hub=False`, preserves any existing `README.md` that lacks the StaticLMs marker comment, and skips
        writing a card inside Trainer `checkpoint-*` directories. Saving again into a directory where `StaticLMTrainer`
        wrote a training card overwrites it with a card without training metrics unless the marker comment was removed.
        When `push_to_hub=True`, generates a StaticLMs card only if the target Hub repository's default branch has no
        `README.md`, and writes the uploaded or remote Hub card to `save_directory/README.md` (replacing any existing
        local `README.md`).
        """
        super().save_pretrained(save_directory, is_main_process, state_dict, push_to_hub, *args, **kwargs)
        # With push_to_hub, _upload_modified_files has already written the card it uploaded.
        checkpoint = Path(save_directory).name.startswith(f'{PREFIX_CHECKPOINT_DIR}-')
        if is_main_process and not checkpoint and not push_to_hub:
            write_model_card(self, save_directory)

    def _upload_modified_files(
        self, working_dir: str | os.PathLike[str], repo_id: str, *args: Any, **kwargs: Any
    ) -> Any:
        """Replace transformers' default `README.md` in `working_dir` when `repo_id`'s default branch has none."""
        readme = Path(working_dir) / 'README.md'
        if not HfApi().file_exists(repo_id, 'README.md', token=kwargs.get('token')):
            readme.unlink()  # write_model_card keeps a card without MARKER, such as transformers' own
            # PreTrainedModel.push_to_hub appends the tags it is given to model_tags.
            write_model_card(self, working_dir, model_id=repo_id, tags=self.model_tags)
        return super()._upload_modified_files(working_dir, repo_id, *args, **kwargs)

    @classmethod
    def from_model2vec(
        cls,
        model_name_or_path: str | Path,
        *,
        revision: str | None = None,
        output_model_name_or_path: str | Path | None = None,
        output_revision: str | None = None,
        tokenizer_name_or_path: str | Path | None = None,
        tokenizer_revision: str | None = None,
        random_seed: int | None = None,
        config: StaticLMConfig | None = None,
        **config_kwargs: Any,
    ) -> Self:
        """Initialize a fresh StaticLM model from a model2vec static embedding table.

        Loads the static table, sets `vocab_size` and `embedding_size` on the configuration, records table provenance
        (`static_model_id`, resolved `static_model_revision`, `static_model_sha256`, and `static_table_random_seed`),
        and initializes the other layers as `cls(config, table)` does.

        Args:
            model_name_or_path (`str` or `os.PathLike`):
                model2vec Hub repository ID (such as `minishlab/potion-base-8M`) or local directory containing
                `model.safetensors`.
            revision (`str`, *optional*):
                Hub branch, tag, or commit hash of `model_name_or_path`.
            output_model_name_or_path (`str` or `os.PathLike`, *optional*):
                model2vec Hub repository ID or local directory for a separate output static table with an identical
                vocabulary. Sets `output_embedding_size` on head models whose `output_embedding` uses static rows.
            output_revision (`str`, *optional*):
                Hub branch, tag, or commit hash of `output_model_name_or_path`.
            tokenizer_name_or_path (`str` or `os.PathLike`, *optional*):
                Alternative tokenizer whose tokens match a prefix of `model_name_or_path`'s vocabulary ID for ID.
                Truncates a larger static table to the first `len(tokenizer)` rows before median-norm scaling and
                records the original table length in `static_table_rows`.
            tokenizer_revision (`str`, *optional*):
                Hub branch, tag, or commit hash of `tokenizer_name_or_path`.
            random_seed (`int`, *optional*):
                Replace the input static table with standard normal noise drawn from this seed (see
                `load_static_table`).
            config (`StaticLMConfig`, *optional*):
                Base model configuration (deep-copied before setting table fields). When `None`, builds
                `StaticLMConfig(**config_kwargs)`.
            **config_kwargs (`dict[str, Any]`, *optional*):
                `StaticLMConfig` keyword arguments (such as `input_embedding='static'` or `text_config=...`) used when
                `config` is `None`. `from_pretrained` options such as `device_map` or `token` are rejected; move the
                returned model with `.to(...)` and configure Hub authentication via `HF_TOKEN`.

        Returns:
            `Self`: The new model.

        Raises:
            TypeError: If called on an abstract base class (`StaticLMPreTrainedModel` or `StaticLMHeadModel`), if
                `config` is not a `StaticLMConfig`, or if both `config` and `config_kwargs` are passed.
            ValueError: If `config_kwargs` contains unknown fields, if the configuration is invalid, if revision or
                separate-output arguments are inconsistent, or if tokenizer/vocabulary checks fail.
        """
        if cls in (StaticLMPreTrainedModel, StaticLMHeadModel):
            raise TypeError(
                f'{cls.__name__} is a base class without a model of its own; call from_model2vec on StaticLMModel, '
                'StaticLMForCausalLM, StaticLMForMaskedLM or StaticLMForSequenceClassification'
            )
        if config is None:
            check_known_keys(StaticLMConfig, config_kwargs, 'from_model2vec')
            config = StaticLMConfig(**config_kwargs)
        elif not isinstance(config, StaticLMConfig):
            raise TypeError(f'config must be a StaticLMConfig, got {type(config).__name__}')
        elif config_kwargs:
            raise TypeError(
                f'from_model2vec got both config and the config fields {sorted(config_kwargs)}: the keywords build '
                'a config when none is given; set the fields on config instead'
            )
        else:
            config = copy.deepcopy(config)
        if output_model_name_or_path is None and output_revision is not None:
            raise ValueError('output_revision needs output_model_name_or_path')
        if output_model_name_or_path is not None and not issubclass(cls, StaticLMHeadModel):
            raise ValueError(f'{cls.__name__} has no output layer, so it takes no output_model_name_or_path')
        if tokenizer_name_or_path is None and tokenizer_revision is not None:
            raise ValueError('tokenizer_revision needs tokenizer_name_or_path')
        if tokenizer_revision is not None and Path(tokenizer_name_or_path or '').is_dir():
            raise ValueError(
                f'{tokenizer_name_or_path} is a local directory, so revision={tokenizer_revision!r} cannot apply to it'
            )
        source = static_model_file(model_name_or_path, revision)
        rows = None
        if tokenizer_name_or_path is not None:
            rows = _rows_for_tokenizer(
                (model_name_or_path, source.revision),
                (tokenizer_name_or_path, tokenizer_revision),
                static_table_rows(source.path),
            )
        if rows is not None and output_model_name_or_path is not None:
            # The output table would need the same cut and its own check against the tokenizer.
            raise ValueError('a separate output table is not read beside a table cut to the tokenizer')
        table = read_static_table(source.path, random_seed, rows)
        config.vocab_size, config.embedding_size = table.shape
        source.record(config, TableSlot.INPUT)
        config.static_table_random_seed = random_seed
        config.static_table_rows = None if rows is None else static_table_rows(source.path)
        tables = {'static_table': table}
        if output_model_name_or_path is not None:
            tables['output_static_table'] = _read_output_table(
                config, len(table), (model_name_or_path, source.revision), output_model_name_or_path, output_revision
            )
        elif config.output_embedding_size is not None:
            raise ValueError(
                f'the model config states output_embedding_size={config.output_embedding_size}, a separate output '
                'table, but output_model_name_or_path is not given'
            )
        config.validate()
        # What AutoModelFor*.from_config calls: it applies the config's dtype and DeepSpeed ZeRO-3's init.
        return cast(Self, cls._from_config(config, **tables))

    def to_static_model(self, tokenizer: PreTrainedTokenizerFast, normalize: bool = False) -> 'StaticModel':
        """Export the model's input token representations as a model2vec `StaticModel`.

        Evaluates `input_embedding` on each token ID `0 .. vocab_size - 1` to produce a `(vocab_size, hidden_size)`
        table (prior to positional encoding or Transformer layers) that embeds text by averaging token vectors. Save
        the returned `StaticModel` to its own directory, because `StaticModel.save_pretrained` writes a model2vec
        `config.json`.

        Args:
            tokenizer (`PreTrainedTokenizerFast`):
                Fast tokenizer matching the model's `vocab_size`.
            normalize (`bool`, *optional*, defaults to `False`):
                Passed to `StaticModel(..., normalize=normalize)` to L2-normalize output text embeddings.

        Returns:
            `StaticModel`: Exported model2vec static embedding model.

        Raises:
            TypeError: If `tokenizer` is not a `PreTrainedTokenizerFast`.
            ValueError: If the tokenizer vocabulary size does not equal `self.config.vocab_size`.
            ImportError: If `model2vec` is not installed (`pip install 'staticlms[model2vec]'`).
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
            raise ImportError("to_static_model needs model2vec: pip install 'staticlms[model2vec]'") from error
        model = self.base_model
        assert isinstance(model, StaticLMModel)
        ids = torch.arange(self.config.vocab_size, device=model.device)
        with torch.no_grad():
            rows = torch.cat([model.embed_input_ids(batch[None])[0] for batch in ids.split(EXPORT_ROWS)])
        return StaticModel(rows.float().cpu().numpy(), tokenizer.backend_tokenizer, normalize=normalize)

    def resize_token_embeddings(
        self, new_num_tokens: int | None = None, pad_to_multiple_of: int | None = None, mean_resizing: bool = True
    ) -> nn.Embedding:
        """Unsupported: vocabulary size is fixed by the static embedding table.

        Raises:
            NotImplementedError: Always raised.
        """
        raise NotImplementedError(
            f'{type(self).__name__} cannot resize its token embeddings: its vocabulary is the '
            f'{self.config.vocab_size} rows of its static table. For another vocabulary, build a model from a static '
            'table of that vocabulary (from_model2vec) and train it.'
        )

    def set_input_embeddings(self, value: nn.Module) -> None:
        """Unsupported: `StaticLMModel.forward` passes `static_table` to the configured input embedding module.

        Raises:
            NotImplementedError: Always raised.
        """
        raise NotImplementedError(
            f'{type(self).__name__} cannot take another input embedding: its forward passes the static table to the '
            'input embedding, and the rows of that table fix the vocabulary. Choose the input with '
            'config.input_embedding and build a new model.'
        )

    @classmethod
    def from_pretrained(cls, *args: Any, output_loading_info: bool = False, **kwargs: Any) -> Any:
        """Load a saved StaticLM model while rejecting incompatible heads or missing static tables.

        Raises:
            ValueError: If a causal or masked LM class loads a checkpoint saved from the other LM head (`StaticLMModel`
                can load any head checkpoint, and head classes can load a body-only checkpoint); if a required
                `static_table` buffer is missing or shape-mismatched (which `transformers` would otherwise leave
                zero-filled); or if a `static_init` `rows_table` parameter is missing or shape-mismatched.
        """
        # transformers annotates the return as the model alone, also with output_loading_info.
        model, loading_info = cast(
            tuple[PreTrainedModel, dict[str, Any]],
            super().from_pretrained(*args, output_loading_info=True, **kwargs),
        )
        _refuse_other_head(cls, model, loading_info)
        if error := missing_table_error(cls, loading_info):
            raise error
        rows = sorted(key for key in loading_info['missing_keys'] if key.endswith('rows_table'))
        rows += sorted(key for key, *_ in loading_info['mismatched_keys'] if key.endswith('rows_table'))
        if rows:
            raise ValueError(
                f'the checkpoint has no {rows} of the shape the config states: these trained copies of static rows start from the static table only '
                'when the model is built with it, and would stay all zero. Build the model with its tables '
                f'({cls.__name__}(config, static_table, ...)) and load the checkpoint into it with '
                'load_state_dict(state_dict, strict=False).'
            )
        return (model, loading_info) if output_loading_info else model


class StaticLMModel(StaticLMPreTrainedModel):
    """Body model without a task head: maps `input_ids` through `input_embedding` and `text_model`.

    Replaces the backbone's native token embedding table with the mode selected by `config.input_embedding` (`learned`,
    `learned_proj`, `static`, `static_direct`, `static_small`, `static_unit`, `static_init`, or `small_only`)
    and feeds the resulting embeddings into the `config.text_config` backbone via `inputs_embeds`.

    Args:
        config (`StaticLMConfig`):
            Model configuration.
        static_table (`torch.Tensor`, *optional*):
            `(vocab_size, embedding_size)` preprocessed static table. Registered as the `static_table` buffer and saved
            in checkpoints when read by the input layer (`TableUse.READ`) or shared by the output layer
            (`config.output_embedding_size` is `None`). Copied into `rows_table` for `static_init`, and ignored by
            other modes. Omit (`None`) when loading weights afterwards via `from_pretrained`.

    Raises:
        ValueError: If `config` violates any `StaticLMConfig.validate_static_lm` constraint. `from_pretrained` keyword
            arguments and attribute assignments skip this check.
    """

    static_table: torch.Tensor | None
    """Frozen `(vocab_size, embedding_size)` static table buffer, or `None` when no layer reads it."""
    table_plan: TablePlan
    # Every rank holds the same frozen table, so DDP need not broadcast its V x D values at every step.
    _ddp_params_and_buffers_to_ignore: ClassVar[tuple[str, ...]] = ('static_table',)
    card_pipeline_tag = 'feature-extraction'
    components: ClassVar[dict[str, tuple[str, ...]]] = {'input': ('input_embedding',), 'body': ('text_model',)}

    def __init__(self, config: StaticLMConfig, static_table: torch.Tensor | None = None) -> None:
        super().__init__(config)
        config.validate_static_lm()
        # Held so that forward follows the module as built, whatever the registry holds later.
        self.table_plan = plan = TablePlan.of(config)
        held = check_table_shape(config, static_table, TableSlot.INPUT) if plan.body_holds_table else None
        self.register_buffer('static_table', held)
        text_config = config.get_text_config()
        if (
            config.input_embedding == 'static_direct'
            or (config.input_embedding == 'static' and config.input_proj_init == 'identity')
        ) and config.embedding_size != text_config.hidden_size:
            raise ValueError(
                f'Input table width {config.embedding_size} must equal model width {text_config.hidden_size}'
            )
        spec = INPUT_EMBEDDINGS[config.input_embedding]
        self.input_embedding = spec.build(config.vocab_size, config.embedding_size, text_config.hidden_size)
        if plan.input is TableUse.INIT:
            _fill_trained_rows(self.input_embedding, check_table_shape(config, static_table, TableSlot.INPUT))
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
        resolved = self.text_model.config._attn_implementation
        # FULL_BLOCK_SDPA: a config this class built a Transformer from before (it shares the text_config).
        if resolved not in (FULL_BLOCK_SDPA, *ATTENTION_IMPLEMENTATIONS):
            # transformers takes a Hub kernel for flash_attention_2 when flash-attn is missing and `kernels` is not.
            raise ValueError(
                f'the Transformer would run attention {resolved!r}; StaticLMs takes {list(ATTENTION_IMPLEMENTATIONS)} '
                f'only (for flash_attention_2: {FLASH_ATTN_INSTALL})'
            )
        self._apply_full_block_sdpa()
        # The input embedding replaces the Transformer's token table. Kept, the table would be a trained parameter
        # that never gets a gradient, which DDP rejects.
        self.text_model.set_input_embeddings(None)
        self.post_init()

        if isinstance(self.input_embedding, StaticDirectInput):
            del self.input_embedding.proj
        elif config.input_proj_init == 'identity':
            assert isinstance(self.input_embedding, (ProjectedInput, ProjectedLearnedInput))
            proj = self.input_embedding.proj
            if not proj.weight.is_meta:
                nn.init.eye_(proj.weight)
                nn.init.zeros_(proj.bias)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Embed ids for the backbone, whose parameters may have lower precision than the frozen buffer."""
        x: torch.Tensor = self.input_embedding(input_ids, self.input_table)
        if isinstance(self.input_embedding, StaticDirectInput):
            return x.to(self.text_model.dtype)
        return x

    def _apply_full_block_sdpa(self) -> None:
        if (
            self.text_model.config._attn_implementation == 'sdpa'
            and _uses_attention_functions(self.text_model)
            and _full_blocks_need_no_mask(self.config.get_text_config())
        ):
            self.text_model.config._attn_implementation = FULL_BLOCK_SDPA

    def make_cache(self) -> Cache | None:
        """Build a fresh decoding cache for `text_model`, or `None` when the backbone accepts no external cache."""
        maker = getattr(self.text_model, 'make_cache', None)
        if maker is not None:
            return cast(Cache | None, maker())
        text_config = self.text_model.config
        if text_config.model_type in OWN_CACHE_MODEL_TYPES:
            return None
        if text_config.model_type == 'lfm2' and 'full_attention' not in getattr(text_config, 'layer_types', ()):
            return None
        return DynamicCache(config=self.config)

    @property
    def input_table(self) -> torch.Tensor | None:
        """`torch.Tensor` or `None`: Static table passed to `input_embedding` (`static_table` under `TableUse.READ`,
        else `None`)."""
        if self.table_plan.input is TableUse.READ:
            return self.static_table
        return None

    def check_packing(self) -> None:
        """Verify that the backbone supports 4D intra-document attention masks for sequence packing.

        Raises:
            ValueError: If any layer uses windowed/non-full attention (such as `sliding_window` or ModernBERT
                `local_attention`), if `attn_implementation='flash_attention_2'` is active, or if causal vs.
                bidirectional attention cannot be determined.
        """
        text_config = self.config.get_text_config()
        layer_types = getattr(text_config, 'layer_types', None)
        windowed = sorted(set(layer_types) - {'full_attention'}) if layer_types is not None else []
        if not windowed and _has_sliding_window(text_config):
            windowed = ['sliding_window']
        if windowed:
            raise ValueError(
                f'packing needs full attention in every layer, but {text_config.model_type} has layers of '
                f'{", ".join(map(repr, windowed))}; set packing: false, or for ModernBERT '
                'global_attn_every_n_layers: 1 in text_config'
            )
        _ = self.attends_causally  # raises when it cannot tell
        if self.text_model.config._attn_implementation == FLASH_ATTENTION_2:
            raise ValueError(
                "packing needs a 4D attention mask, which attn_implementation='flash_attention_2' does not take; use "
                'sdpa or eager'
            )

    @cached_property
    def attends_causally(self) -> bool:
        """Whether the backbone applies causal attention, inspected from `text_config.is_causal` and attention modules.

        Raises:
            ValueError: If `text_config.is_causal` is not `False` and no submodule defines a boolean `is_causal`.
        """
        text_config = self.config.get_text_config()
        # transformers' create_causal_mask builds a bidirectional mask for a config with is_causal false, whatever
        # its attention modules declare.
        if getattr(text_config, 'is_causal', True) is False:
            return False
        # A causal Transformer declares it on its self-attention; its cross-attention, if any, declares False.
        declared = {m.is_causal for m in self.text_model.modules() if isinstance(getattr(m, 'is_causal', None), bool)}
        if not declared:
            raise ValueError(
                f'cannot tell whether {text_config.model_type} attends causally: no module declares is_causal'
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
        """Compute contextual hidden states for `input_ids`.

        Args:
            input_ids (`torch.Tensor`):
                `(B, T)` token IDs.
            attention_mask (`torch.Tensor`, *optional*):
                `(B, T)` padding mask (`1` for tokens, `0` for padding), forwarded to `text_model`.
            position_ids (`torch.Tensor`, *optional*):
                `(B, T)` position indices forwarded to `text_model`. `generate` derives them from `attention_mask`, so
                a left-padded prompt starts at position 0.
            cache (`Cache`, *optional*):
                Key-value or `MixerCache` state from prior decoding steps.
            use_cache (`bool`, *optional*):
                Whether to return or update `cache`.
            token_type_ids (`torch.Tensor`, *optional*):
                Accepted and ignored so callers such as `sentence-transformers` can unpack full tokenizer outputs
                without triggering lookups on the removed backbone token table.
            document_ids (`torch.Tensor`, *optional*):
                `(B, T)` per-token document indices for packed sequences (`-1` at padding). Builds a 4D intra-document
                attention mask and resets `position_ids` to `0` at each document boundary. Mutually exclusive with
                `cache`, `attention_mask`, and `position_ids`.
            **kwargs (`dict[str, Any]`, *optional*):
                Additional keyword arguments forwarded to `text_model`.

        Returns:
            `BaseModelOutputWithPast`: Backbone outputs with `(B, T, H)` `last_hidden_state`.

        Raises:
            ValueError: If sequence length plus cached tokens exceeds `max_position_embeddings` (a Transformer without
                one has no limit); if `document_ids` is combined with `cache`, `attention_mask`, `position_ids`, or an
                incompatible backbone (`check_packing`);
                or if `cache` is passed to a backbone that keeps its state in a cache of its own
                (`OWN_CACHE_MODEL_TYPES`, such as xLSTM).
        """
        if cache is not None and self.text_model.config.model_type in OWN_CACHE_MODEL_TYPES:
            raise ValueError(
                f'{type(self.text_model).__name__} keeps its state in a cache of its own, which generate does not '
                'build: it cannot generate here, but it can be trained and scored'
            )
        limit = getattr(self.config.get_text_config(), 'max_position_embeddings', None)
        if limit is not None:
            # The longest sequence of a padded batch has no padding, so its positions run up to this count.
            positions = (cache.get_seq_length() if cache is not None else 0) + input_ids.shape[1]
            if positions > limit:
                raise ValueError(
                    f'the input needs {positions} positions, but the Transformer has max_position_embeddings={limit}'
                )
        inputs_embeds = self.embed_input_ids(input_ids)
        if document_ids is not None:
            if cache is not None:
                raise ValueError('document_ids are for packed training and scoring, not with a cache (generate)')
            for name, given in (('attention_mask', attention_mask), ('position_ids', position_ids)):
                if given is not None:
                    raise ValueError(f'document_ids make the attention mask and the positions; got {name} too')
            self.check_packing()
            attention_mask, position_ids = _packed_attention(document_ids, self.attends_causally, inputs_embeds.dtype)
        if self.text_model.config._attn_implementation == FLASH_ATTENTION_2 and (
            document_ids is not None or (attention_mask is not None and attention_mask.dim() == 4)
        ):
            raise ValueError(
                "attn_implementation='flash_attention_2' takes a 2D padding mask only: packed rows (document_ids) "
                'and 4D attention masks need sdpa or eager'
            )
        if self.text_model.config._attn_implementation == FULL_BLOCK_SDPA:
            kwargs['full_block'] = attention_mask is None and position_ids is None and cache is None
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
            attentions=out.get('attentions'),
        )


class StaticLMHeadModel(StaticLMPreTrainedModel):
    """Base of the models that put an output layer `lm_head` on a `StaticLMModel` held as `model`.

    `config.output_embedding` decides the output layer. A layer that reads static rows (`TableUse.READ`) scores
    against the input's static table, or against a separate output table held as the buffer
    `output_static_table` when `config.output_embedding_size` is set. With `config.output_static_unit` it scores
    against the rows of that table scaled to length 1, held as the buffer `output_unit_table`. A `static_init` layer
    copies the rows of that table when it is built, and the model does not hold the separate table.
    """

    model: StaticLMModel
    output_static_table: torch.Tensor | None
    """The separate output table, `None` unless the output layer reads one."""
    output_unit_table: torch.Tensor
    output_tied: bool
    # Every rank holds the same frozen tables, so DDP need not broadcast their V x D values at every step.
    _ddp_params_and_buffers_to_ignore: ClassVar[tuple[str, ...]] = (
        'model.static_table',
        'output_static_table',
        'output_unit_table',
    )
    components: ClassVar[dict[str, tuple[str, ...]]] = {
        'input': ('model.input_embedding',),
        'body': ('model.text_model',),
        'output': ('lm_head',),
    }

    @property
    def static_table(self) -> torch.Tensor | None:
        """`torch.Tensor` or `None`: Frozen static table buffer on `self.model`, or `None` when unused."""
        return self.model.static_table

    def _add_lm_head(
        self,
        config: StaticLMConfig,
        static_table: torch.Tensor | None,
        output_static_table: torch.Tensor | None,
        hidden_size: int,
    ) -> None:
        """Build the output layer `lm_head` of a head model, and hold its separate output table if it reads one.

        Call after building `model`, which checks the config and holds the input's table, and before `post_init`.

        Args:
            config: Model configuration.
            static_table: The input's static table, which a `static_init` layer copies when the config names no
                separate output table.
            output_static_table: The separate output table.
            hidden_size: Width of the states the output layer reads.
        """
        if not self.model.table_plan.separate_output and output_static_table is not None:
            raise ValueError('output_static_table was given, but config.output_embedding_size is None')
        spec = OUTPUT_EMBEDDINGS[config.output_embedding]
        plan = self.model.table_plan
        slot = plan.output_slot
        table = output_static_table if slot is TableSlot.OUTPUT else static_table
        held = check_table_shape(config, table, slot) if plan.head_holds_output_table else None
        self.register_buffer('output_static_table', held)
        if config.output_static_unit:
            # Scaled once rather than in every forward pass, which would add a pass over the (V, D) table to each
            # generated token. Not saved: from_pretrained rebuilds a buffer that is not saved after loading the
            # weights and fills it through `_init_weights`, and load_state_dict runs the hook.
            self.register_buffer('output_unit_table', torch.empty_like(self._stored_output_table), persistent=False)
            self.register_load_state_dict_post_hook(_scale_output_rows)
        width = slot.width(config)
        self.output_tied = spec.tied
        self.lm_head = spec.build(config.vocab_size, width, hidden_size, config.output_small_size)
        if plan.output is TableUse.INIT:
            _fill_trained_rows(self.lm_head, check_table_shape(config, table, slot))

    def _init_weights(self, module: nn.Module) -> None:
        super()._init_weights(module)
        # Also runs on the weights a checkpoint lacks, such as an output layer put on a saved body.
        if isinstance(module, TiedOutput):
            init.zeros_(module.bias)
        if isinstance(module, ProjectedOutput):
            init.zeros_(module.bias)
            if module.small is not None:
                init.normal_(module.small, std=module.row_scale * module.small.shape[1] ** -0.5)
        if module is self and self.config.output_static_unit:
            _scale_output_rows(self)

    @property
    def _stored_output_table(self) -> torch.Tensor:
        table = self.output_static_table if self.model.table_plan.separate_output else self.static_table
        assert table is not None, 'only an output layer that reads static rows has an output table'
        return table

    @property
    def output_table(self) -> torch.Tensor | None:
        """`torch.Tensor` or `None`: Table passed to `lm_head` (`output_static_table` or `static_table`, unit-scaled
        when `output_static_unit` is set; the learned `(V, H)` input matrix for `'tied'`; or `None` otherwise)."""
        if self.output_tied:
            return cast(LearnedInput, self.model.input_embedding).embedding.weight
        if self.model.table_plan.output is not TableUse.READ:
            return None
        if self.config.output_static_unit:
            return self.output_unit_table
        return self._stored_output_table

    def output_cost(self) -> OutputCost:
        """Return trainable parameter count, frozen element count, and per-token MACs of `lm_head`.

        Raises:
            NotImplementedError: If `lm_head` does not implement `cost()`.
        """
        cost = getattr(self.lm_head, 'cost', None)
        if cost is None:
            raise NotImplementedError(f'{type(self.lm_head).__name__} has no cost()')
        return cost()


def require_packing_support[M: StaticLMHeadModel](model: PreTrainedModel, head: type[M]) -> M:
    """`model`, if it is a `head` (a `static_lm` model with an output layer) whose Transformer
    `StaticLMModel.check_packing` accepts, so that packed rows are refused before any text is tokenized for them."""
    if not isinstance(model, head):
        # The packing setting is what is wrong for this model, as with the other packing checks.
        raise ValueError(  # noqa: TRY004
            f'packing supports static_lm models ({head.__name__}), not {type(model).__name__}'
        )
    model.model.check_packing()
    return model


def _scale_output_rows(model: nn.Module, incompatible_keys: object = None) -> None:
    """Fill `output_unit_table` from the output table, with every row scaled to length 1 (0 stays 0).

    Also the load_state_dict post hook of a model with `output_static_unit`, which ignores `incompatible_keys`.
    """
    assert isinstance(model, StaticLMHeadModel)
    with torch.no_grad():
        model.output_unit_table.copy_(F.normalize(model._stored_output_table, dim=-1))


class StaticLMForCausalLM(StaticLMHeadModel, GenerationMixin):
    """Causal language model combining `StaticLMModel` with a vocabulary output head (`logits[:, t]` predicts `t + 1`).

    `config.output_embedding` selects the output head (`'learned'`, `'static'`, `'static_small'`, `'static_init'`,
    `'small_only'`, or `'tied'`). Use a causal backbone in `config.text_config` (`gpt2`, `llama`, `lfm2`,
    `mixer_body`, ...); bidirectional backbones (`bert`, `modernbert`, ...) attend to future tokens and should use
    `StaticLMForMaskedLM` instead.

    Args:
        config (`StaticLMConfig`):
            Model configuration.
        static_table (`torch.Tensor`, *optional*):
            `(vocab_size, embedding_size)` preprocessed static table; see `StaticLMModel`.
        output_static_table (`torch.Tensor`, *optional*):
            `(vocab_size, output_embedding_size)` preprocessed output static table when `config.output_embedding_size`
            is set. Registered as `output_static_table` under `TableUse.READ`, or copied into `lm_head.rows_table` for
            `static_init`. Omit (`None`) when loading weights afterwards via `from_pretrained`.
    """

    # The Trainer takes a `forward` with `**kwargs` as one that normalizes its loss by `num_items_in_batch`, and then
    # stops dividing the loss by the gradient accumulation steps. This loss is a plain mean over the batch.
    accepts_loss_kwargs = False
    card_pipeline_tag = 'text-generation'

    def __init__(
        self,
        config: StaticLMConfig,
        static_table: torch.Tensor | None = None,
        output_static_table: torch.Tensor | None = None,
    ) -> None:
        super().__init__(config)
        self.model = StaticLMModel(config, static_table)
        self._add_lm_head(config, static_table, output_static_table, config.get_text_config().hidden_size)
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
        return_logits: bool = True,
        **kwargs: Any,
    ) -> CausalLMOutputWithPast:
        """Compute next-token logits and optional causal cross-entropy loss.

        Args:
            input_ids (`torch.Tensor`):
                `(B, T)` token IDs.
            attention_mask (`torch.Tensor`, *optional*):
                `(B, T)` padding mask (`1` for tokens, `0` for padding).
            position_ids (`torch.Tensor`, *optional*):
                `(B, T)` position indices; see `StaticLMModel.forward`.
            cache (`Cache`, *optional*):
                Key-value or `MixerCache` state from prior decoding steps.
            use_cache (`bool`, *optional*):
                Whether to return or update `cache`. Defaults to `False` when `labels` is provided, and otherwise
                follows the backbone's `use_cache` setting.
            labels (`torch.Tensor`, *optional*):
                `(B, T)` target token IDs (shifted internally so `logits[:, t]` predicts `labels[:, t + 1]`; `-100` is
                ignored).
            token_type_ids (`torch.Tensor`, *optional*):
                Accepted and ignored so `model.generate(**tokenizer(text, return_tensors='pt'))` works directly.
            return_logits (`bool`, *optional*, defaults to `True`):
                Whether to include `logits` in the returned output. `StaticLMTrainer` passes `False` in training
                when only `loss` is read, so mixed precision does not cast the `(B, T, V)` tensor to fp32.
            **kwargs (`dict[str, Any]`, *optional*):
                Additional keyword arguments forwarded to `StaticLMModel`.

        Returns:
            `CausalLMOutputWithPast`: Output containing `(B, T, V)` `logits` (`None` when `return_logits=False`) and
            mean next-token cross-entropy `loss` when `labels` is provided.
        """
        if labels is not None and use_cache is None:
            use_cache = False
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
            logits=logits if return_logits else None,
            cache=out.cache,
            hidden_states=out.hidden_states,
            attentions=out.get('attentions'),
        )


class StaticLMForMaskedLM(StaticLMHeadModel):
    """Masked language model combining `StaticLMModel`, a nonlinear head transform, and a vocabulary output layer.

    Designed for bidirectional backbones (`bert`, `modernbert`, ...) in `config.text_config`; the trained
    `StaticLMModel` body serves as a sentence encoder for `sentence-transformers`. Applies
    `Linear -> GELU -> LayerNorm` between `last_hidden_state` and `lm_head` (configured by `config.output_embedding`),
    predicting token `t` at `logits[:, t]`.

    Args:
        config (`StaticLMConfig`):
            Model configuration.
        static_table (`torch.Tensor`, *optional*):
            `(vocab_size, embedding_size)` preprocessed static table; see `StaticLMModel`.
        output_static_table (`torch.Tensor`, *optional*):
            Separate output static table; see `StaticLMForCausalLM`.
    """

    # See StaticLMForCausalLM: the loss is a plain mean over the masked tokens of the batch.
    accepts_loss_kwargs = False
    card_pipeline_tag = 'fill-mask'
    # The transform belongs to the masked head, which sentence-transformers leaves out with the output layer.
    components: ClassVar[dict[str, tuple[str, ...]]] = {
        'input': ('model.input_embedding',),
        'body': ('model.text_model',),
        'output': ('transform', 'lm_head'),
    }
    masked_head_modules: ClassVar[tuple[str, ...]] = ('transform',)
    """Submodule names unique to the masked LM head, checked by `from_pretrained` to tell causal and masked LM
    checkpoints apart."""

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
        self._add_lm_head(config, static_table, output_static_table, hidden_size)
        self.post_init()

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        return_logits: bool = True,
        **kwargs: Any,
    ) -> MaskedLMOutput:
        """Compute masked-token logits and optional cross-entropy loss.

        Args:
            input_ids (`torch.Tensor`):
                `(B, T)` token IDs with masked positions replaced (see `DataCollatorForLanguageModeling`).
            attention_mask (`torch.Tensor`, *optional*):
                `(B, T)` padding mask (`1` for tokens, `0` for padding).
            position_ids (`torch.Tensor`, *optional*):
                `(B, T)` position indices; see `StaticLMModel.forward`.
            labels (`torch.Tensor`, *optional*):
                `(B, T)` target token IDs at masked positions and `-100` elsewhere (unshifted).
            return_logits (`bool`, *optional*, defaults to `True`):
                Whether to include `logits` in the returned output; see `StaticLMForCausalLM.forward`.
            **kwargs (`dict[str, Any]`, *optional*):
                Additional keyword arguments forwarded to `StaticLMModel` (including `token_type_ids`).

        Returns:
            `MaskedLMOutput`: Output containing `(B, T, V)` `logits` (or `(N, V)` at the `N` positions where
            `labels != -100` when `self.training` and `config.score_masked_only` are `True`, or `None` when
            `return_logits=False`) and mean cross-entropy `loss` when `labels` is provided.
        """
        out = self.model(input_ids, attention_mask=attention_mask, position_ids=position_ids, **kwargs)
        hidden = out.last_hidden_state
        if labels is not None and self.config.score_masked_only and self.training:
            scored = labels != -100
            hidden, labels = hidden[scored], labels[scored]
        logits = self.lm_head(self.transform(hidden), self.output_table)
        loss = None
        if labels is not None:
            loss = self.loss_function(logits=logits, labels=labels, vocab_size=self.config.vocab_size)
        return MaskedLMOutput(
            loss=loss,
            logits=logits if return_logits else None,
            hidden_states=out.hidden_states,
            attentions=out.attentions,
        )


class StaticLMForSequenceClassification(StaticLMPreTrainedModel):
    """Sequence classification and regression model built on `StaticLMModel` with pooling, dropout, and a linear head.

    Pools sequence hidden states via `config.classifier_pooling` (`'mean'` over non-padding tokens or `'cls'` at index
    0), applies `config.classifier_dropout`, and projects to `config.num_labels`. Computes MSE regression loss when
    `num_labels == 1` and single- or multi-label cross-entropy otherwise (`config.problem_type`). Calling
    `from_pretrained` on a `StaticLMForMaskedLM` or `StaticLMModel` checkpoint loads the pretrained body and
    initializes `classifier` randomly.

    Args:
        config (`StaticLMConfig`):
            Model configuration, including `num_labels`.
        static_table (`torch.Tensor`, *optional*):
            `(vocab_size, embedding_size)` preprocessed static table; see `StaticLMModel`.
    """

    model: StaticLMModel
    accepts_loss_kwargs = False
    card_pipeline_tag = 'text-classification'
    components: ClassVar[dict[str, tuple[str, ...]]] = {
        'input': ('model.input_embedding',),
        'body': ('model.text_model',),
        'classifier': ('classifier',),
    }
    # Every rank holds the same frozen table, so DDP need not broadcast its V x D values at every step.
    _ddp_params_and_buffers_to_ignore: ClassVar[tuple[str, ...]] = ('model.static_table',)

    def __init__(self, config: StaticLMConfig, static_table: torch.Tensor | None = None) -> None:
        super().__init__(config)
        assert config.num_labels is not None  # the config sets 2 labels when it is given none
        self.model = StaticLMModel(config, static_table)
        self.dropout = nn.Dropout(config.classifier_dropout)
        self.classifier = nn.Linear(config.get_text_config().hidden_size, config.num_labels)
        self.post_init()

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> SequenceClassifierOutput:
        """Compute sequence classification or regression logits and optional loss.

        Args:
            input_ids (`torch.Tensor`):
                `(B, T)` token IDs for single sequences or sequence pairs.
            attention_mask (`torch.Tensor`, *optional*):
                `(B, T)` padding mask (`1` for tokens, `0` for padding), used to exclude padding from `'mean'` pooling.
            position_ids (`torch.Tensor`, *optional*):
                `(B, T)` position indices; see `StaticLMModel.forward`.
            labels (`torch.Tensor`, *optional*):
                `(B,)` class indices, `(B,)` float regression targets (`num_labels == 1`), or `(B, num_labels)` multi-
                label targets.
            **kwargs (`dict[str, Any]`, *optional*):
                Additional keyword arguments forwarded to `StaticLMModel` (including `token_type_ids`).

        Returns:
            `SequenceClassifierOutput`: Output containing `(B, num_labels)` `logits` and `loss` when `labels` is
            provided.
        """
        out = self.model(input_ids, attention_mask=attention_mask, position_ids=position_ids, **kwargs)
        hidden = out.last_hidden_state
        if self.config.classifier_pooling == 'cls':
            pooled = hidden[:, 0]
        else:
            if attention_mask is None:
                attention_mask = torch.ones_like(input_ids)
            weights = attention_mask[..., None]
            # The count in float32: bf16 holds integers exactly only up to 256.
            pooled = (hidden * weights.to(hidden.dtype)).sum(dim=1) / weights.sum(dim=1).float().clamp(min=1)
        logits = self.classifier(self.dropout(pooled))
        loss = None
        if labels is not None:
            loss = self.loss_function(labels=labels, pooled_logits=logits, config=self.config)
        return SequenceClassifierOutput(
            loss=loss, logits=logits, hidden_states=out.hidden_states, attentions=out.attentions
        )


def _refuse_other_head(cls: type[PreTrainedModel], model: PreTrainedModel, loading_info: dict[str, Any]) -> None:
    """Refuse a checkpoint of the other head, which transformers would load with a warning.

    A causal head is refused a checkpoint that holds the masked head's own modules (`masked_head_modules`). A masked
    head is refused one that lacks them but holds the output layer `lm_head`: a checkpoint of the body alone, which
    lacks both, gets a new head. The weights decide, not `config.architectures`, which may be missing or name a
    subclass.

    Raises:
        ValueError: The checkpoint is of the other head.
    """
    prefixes = tuple(f'{name}.' for name in StaticLMForMaskedLM.masked_head_modules)
    if issubclass(cls, StaticLMForCausalLM):
        other, problem = StaticLMForMaskedLM, 'holds {keys}, which only the masked head has; loading would drop them'
        keys = sorted(key for key in loading_info['unexpected_keys'] if key.startswith(prefixes))
    elif issubclass(cls, StaticLMForMaskedLM):
        assert isinstance(model, StaticLMForMaskedLM)
        other, problem = (
            StaticLMForCausalLM,
            'holds a trained lm_head but no {keys}; loading would start them at random',
        )
        missing = loading_info['missing_keys']
        keys = sorted(key for key in missing if key.startswith(prefixes))
        if all(f'lm_head.{name}' in missing for name in model.lm_head.state_dict()):
            keys = []
    else:
        return
    if keys:
        architectures = model.config.architectures
        named = f' (config.architectures is {architectures})' if architectures else ''
        raise ValueError(
            f'the checkpoint is of a {other.__name__}{named}, not a {cls.__name__}: it {problem.format(keys=keys)}. '
            f'Load it with {other.__name__}.from_pretrained, or StaticLMModel.from_pretrained for the hidden states '
            'alone.'
        )
