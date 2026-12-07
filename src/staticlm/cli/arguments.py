"""Arguments of `staticlm train`, `staticlm eval`, `staticlm serve` and `staticlm tokenize`, in the form of
transformers' `run_clm.py`: dataclasses read by `HfArgumentParser`.

`read_arguments` reads an optional flat YAML, JSON or TOML file whose keys are the dataclass fields, then the
command-line flags, which take precedence. `validate_arguments` builds each dataclass with pydantic, which converts
the values to the declared types and reports every problem by the argument's name. `config_schema` gives the JSON
Schema of a config file.
"""

import argparse
import dataclasses
import difflib
import importlib
import json
import logging
import tomllib
import typing
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from types import UnionType
from typing import TYPE_CHECKING, Annotated, Any, ClassVar, Literal, NamedTuple, cast

import yaml
from pydantic import ConfigDict, Field, TypeAdapter, ValidationError
from pydantic.dataclasses import dataclass
from pydantic_core import ErrorDetails, to_jsonable_python
from rich_argparse import ArgumentDefaultsRichHelpFormatter
from transformers import HfArgumentParser
from transformers.hf_argparser import DataClassType
from transformers.training_args import trainer_log_levels

from staticlm.backend.onnx import QuantizedLayers
from staticlm.data import FILE_BUILDERS, DataArguments, Split
from staticlm.generator import GENERATION_BACKENDS
from staticlm.sources import parse_source
from staticlm.training_args import StaticLMTrainingArguments

CONFIG_FILE_LOADERS: dict[str, Callable[[str], Any]] = {
    '.yaml': yaml.safe_load,
    '.yml': yaml.safe_load,
    '.json': json.loads,
    '.toml': tomllib.loads,
}
"""How `read_arguments` reads a config file, by its suffix."""


class _HelpFormatter(ArgumentDefaultsRichHelpFormatter):
    # The help is plain text: as rich markup, the [packing] of 'staticlm[packing]' would be dropped as a style.
    help_markup = False
    text_markup = False

    def _get_help_string(self, action: argparse.Action) -> str | None:
        # A required argument has no default, and the default of a --no_ flag is its store_false's, not the field's.
        if action.required or (action.option_strings and action.option_strings[0].startswith('--no_')):
            return action.help
        return super()._get_help_string(action)


if TYPE_CHECKING:
    LogLevel = str
else:
    LogLevel = Literal[tuple(trainer_log_levels)]
"""The names of `TrainingArguments.log_level`, which `EvalArguments.log_level` takes too."""


@dataclass(config=ConfigDict(extra='forbid'))
class ModelArguments:
    """Model architecture and static embedding table arguments for `staticlm train`."""

    _argument_group_name: ClassVar[str] = 'model'

    static_model_name_or_path: Annotated[
        str,
        Field(
            description='model2vec Hub repository ID (such as minishlab/potion-base-8M) or local directory providing '
            'the static embedding table and default tokenizer. Sets vocab_size and embedding_size in the model config.'
        ),
    ]
    static_model_revision: Annotated[
        str | None,
        Field(
            description='Hub branch, tag, or commit hash for static_model_name_or_path. Cannot be used with a local '
            'directory.'
        ),
    ] = None
    output_static_model_name_or_path: Annotated[
        str | None,
        Field(
            description='model2vec Hub repository ID or local directory providing a separate output embedding table '
            'for output_embedding=static, static_small, or static_init (for example minishlab/potion-base-2M paired '
            'with minishlab/potion-base-8M). Must share the exact token-to-ID vocabulary of '
            'static_model_name_or_path. Sets output_embedding_size and ignores static_table_random_seed.'
        ),
    ] = None
    output_static_model_revision: Annotated[
        str | None,
        Field(
            description='Hub branch, tag, or commit hash for output_static_model_name_or_path. Cannot be used with a '
            'local directory.'
        ),
    ] = None
    tokenizer_name_or_path: Annotated[
        str | None,
        Field(
            description='Hub repository ID or local directory of an alternative tokenizer for a static_lm model, '
            'saved with the trained checkpoint. Its vocabulary must match a prefix of the static model tokenizer ID '
            'for ID; extra rows in the static table are truncated (original row count recorded in static_table_rows), '
            'for example training on the first 29,528 rows of minishlab/potion-base-32M with the '
            'minishlab/potion-base-8M tokenizer.'
        ),
    ] = None
    tokenizer_revision: Annotated[
        str | None,
        Field(
            description='Hub branch, tag, or commit hash for tokenizer_name_or_path. Cannot be used with a local '
            'directory.'
        ),
    ] = None
    config_name: Annotated[
        str | None,
        Field(
            description='Path to a model config JSON file (see examples/config/model/). Its model_type selects the '
            'model class.'
        ),
    ] = None
    model_type: Annotated[
        str, Field(description='Model type whose default config is used when config_name is omitted.')
    ] = 'static_lm'
    config_overrides: Annotated[
        str | None,
        Field(
            description='Comma-separated key=value overrides applied to the top-level model config, such as '
            'input_embedding=static,output_embedding=static.'
        ),
    ] = None
    text_config_overrides: Annotated[
        str | None,
        Field(
            description='Comma-separated key=value overrides applied to text_config (the sequence backbone config) of '
            'a static_lm model, such as n_layer=4 for GPT-2.'
        ),
    ] = None
    static_table_random_seed: Annotated[
        int | None,
        Field(
            description='Replace the input static table with standard normal noise drawn from this seed, as a '
            'random-table baseline.'
        ),
    ] = None
    attn_implementation: Annotated[
        Literal['eager', 'sdpa', 'flash_attention_2'] | None,
        Field(
            description='Attention implementation passed to transformers: sdpa (default; omits the causal mask on '
            'full unpadded blocks so PyTorch dispatches to FlashAttention 2 on GPU), eager, or flash_attention_2 '
            "(requires pip install 'staticlm[flash-attn]')."
        ),
    ] = None

    def __post_init__(self) -> None:
        if self.output_static_model_revision is not None and self.output_static_model_name_or_path is None:
            raise ValueError('output_static_model_revision needs output_static_model_name_or_path')
        if self.tokenizer_revision is not None and self.tokenizer_name_or_path is None:
            raise ValueError('tokenizer_revision needs tokenizer_name_or_path')


@dataclass
class DataTrainingArguments(DataArguments):
    """Training dataset, block streaming, and masked language modeling arguments for `staticlm train`."""

    train_file: Annotated[
        str | None,
        Field(
            description=f'Training text file with extension in {sorted(FILE_BUILDERS)} (local path or hf:// URI). '
            'Reads the text column, or the first column when no text column exists.'
        ),
    ] = None
    max_train_samples: Annotated[
        int | None,
        Field(
            ge=1,
            description='Truncate the training data to this many blocks (or the first packed rows when packing is '
            'enabled, which BFD fills with the longest texts of the first 1,000-text batches).',
        ),
    ] = None
    mlm: Annotated[
        bool,
        Field(
            description='Train a masked language model (AutoModelForMaskedLM, for bidirectional backbones such as '
            'bert) instead of a causal language model.'
        ),
    ] = False
    mlm_probability: Annotated[
        float,
        Field(
            ge=0,
            le=1,
            description='Fraction of non-special tokens selected for prediction when mlm is enabled (80 percent '
            'replaced with [MASK], 10 percent replaced with a random token, 10 percent kept unchanged).',
        ),
    ] = 0.15
    train_blocks: Annotated[
        list[str] | None,
        Field(
            min_length=1,
            description='Pre-tokenized block directories created by staticlm tokenize, read in the given order '
            'instead of raw text; max_train_samples keeps the first blocks. Incompatible with text-processing '
            'options such as dataset_name, train_file, validation_file, streaming, and packing (all of '
            'TEXT_ARGUMENTS). Pair with validation_blocks when evaluating during training.',
        ),
    ] = None

    train_sources: Annotated[
        list[str] | None,
        Field(
            min_length=1,
            description='On-the-fly training sources specified as NAME=PATH[,PATH...], where each path is a local or '
            'remote Parquet file (such as hf://datasets/...; globs expand in sorted order) or a pre-tokenized block '
            'directory. Tokenizes in background workers without caching tokenized data on disk, shuffles blocks '
            'within fixed-size windows, mixes multiple sources by train_source_weights, and resumes at the exact '
            'block offset. Reads the first max_train_samples blocks. Requires max_train_samples or max_steps and '
            'dataloader_num_workers=0; incompatible with dataset_name, train_file, train_blocks, streaming, and '
            'packing. Evaluation during training reads validation_file or validation_blocks.',
        ),
    ] = None
    train_source_weights: Annotated[
        list[Annotated[int, Field(ge=1)]] | None,
        Field(
            description='Positive integer sampling weights for train_sources: each cycle of sum(weights) blocks draws '
            'weight[i] blocks from source i. Defaults to 1 per source.'
        ),
    ] = None
    source_exhausted: Annotated[
        Literal['error', 'repeat'],
        Field(
            description='Behavior when a source in train_sources runs out of blocks: error stops training, and repeat '
            'starts a new epoch with freshly shuffled windows.'
        ),
    ] = 'error'
    source_workers: Annotated[
        int | None,
        Field(
            ge=1,
            description='Number of worker processes tokenizing train_sources. Defaults to usable CPU count minus one '
            '(minimum 1).',
        ),
    ] = None
    source_cache_dir: Annotated[
        str | None,
        Field(
            description='Directory for temporary prefetch downloads of remote files in train_sources. Defaults to a '
            'new directory under the system temp directory.'
        ),
    ] = None

    source_window_units: Annotated[
        int,
        Field(
            ge=1,
            description='Shuffle window size per source in units (1,000 Parquet rows or 1,024 pre-tokenized blocks '
            'per unit). Each source prefetches two windows ahead, so reduce this when mixing many sources to bound '
            'memory and startup time.',
        ),
    ] = 16
    source_download: Annotated[
        bool,
        Field(
            description='Download remote Parquet files in train_sources whole into source_cache_dir (two files ahead '
            'per source, about 2 GB per FineWeb file). Set false to fetch only needed row groups over the network '
            'without disk caching, recommended when mixing many sources.'
        ),
    ] = True
    source_exclude_ids: Annotated[
        str | None,
        Field(
            description='Path to a newline-delimited file of document IDs to exclude from Parquet files in '
            'train_sources (matched against the string id column, for example to hold out evaluation documents). '
            'Records the list hash to reject mismatched resumes and logs excluded counts under source_excluded/<name>.'
        ),
    ] = None

    TEXT_ARGUMENTS: ClassVar[tuple[str, ...]] = (*DataArguments.TEXT_ARGUMENTS, 'train_file')
    SOURCE_SETTINGS: ClassVar[tuple[str, ...]] = (
        'source_window_units',
        'source_download',
        'source_exclude_ids',
        'train_source_weights',
        'source_exhausted',
        'source_workers',
        'source_cache_dir',
    )

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.train_sources is not None:
            self._check_sources(self.train_sources)
        else:
            given = [name for name in self.SOURCE_SETTINGS if getattr(self, name) != getattr(type(self), name)]
            if given:
                raise ValueError(f'{given} apply only with train_sources')
            if self.dataset_name is None and self.train_file is None and self.train_blocks is None:
                raise ValueError('set dataset_name, train_file, train_blocks or train_sources')
        if not self.mlm and self.mlm_probability != DataTrainingArguments.mlm_probability:
            raise ValueError(f'mlm_probability={self.mlm_probability} applies only with mlm=true')
        if self.mlm and not self.packing_mask_document_starts:
            raise ValueError('packing_mask_document_starts applies only to a causal language model, not with mlm=true')

    def _check_sources(self, specs: list[str]) -> None:
        others = [
            name
            for name in ('dataset_name', 'train_file', 'train_blocks', 'streaming', 'packing')
            if getattr(self, name) != getattr(type(self), name)
        ]
        if others:
            raise ValueError(f'train_sources is not combined with {others}')
        for spec in specs:
            parse_source(spec)
        weights = self.train_source_weights
        if weights is not None and len(weights) != len(specs):
            raise ValueError(f'train_source_weights has {len(weights)} weights for {len(specs)} train_sources')

    def data_files(self) -> dict[str, str]:
        files = super().data_files()
        return files if self.train_file is None else {'train': self.train_file} | files

    def token_block_dirs(self) -> dict[Split, list[str]]:
        directories = super().token_block_dirs()
        if self.train_blocks is not None:
            directories['train'] = self.train_blocks
        return directories


GENERATION_ARGUMENTS = ('prefix_length', 'max_new_tokens', 'temperatures')
"""Arguments that only `evaluator_name_or_path` puts to use."""

if TYPE_CHECKING:
    BackendName = str
else:
    BackendName = Literal[tuple(GENERATION_BACKENDS)]
"""The names of `staticlm.generator.GENERATION_BACKENDS`, which `EvalArguments.backend` takes."""

BACKEND_SETTINGS: dict[str, tuple[str, ...]] = {
    'torch': (),
    'onnx': ('num_threads', 'quantize', 'file_name', 'provider', 'export'),
}
"""Backend name -> the `BackendArguments` fields passed to its `from_pretrained`. A backend not listed takes none."""

NOT_FOR_BACKENDS = ('evaluator_name_or_path', 'packing')
"""Arguments of `staticlm eval` that change what is measured and do not apply when `backend` is set."""


@dataclass(config=ConfigDict(extra='forbid'), kw_only=True)
class BackendArguments:
    """`StaticLMGenerator` backend options shared by `staticlm eval` and `staticlm serve`.

    Forwards fields listed in `BACKEND_SETTINGS[backend]` to the backend's `from_pretrained` and rejects settings
    that belong to another backend.
    """

    backend: Annotated[BackendName | None, Field(description='Inference backend for StaticLMGenerator.')] = None
    num_threads: Annotated[
        int | None,
        Field(
            ge=0,
            description='For backend=onnx: ONNX Runtime intra_op_num_threads. Defaults to min(4, usable CPUs); pass 0 '
            'to use ONNX Runtime default threading.',
        ),
    ] = None
    quantize: Annotated[
        QuantizedLayers | None,
        Field(
            description='For backend=onnx: run dynamic int8 quantization on the output layer (output) or all linear '
            'layers (linear), loading onnx/model_qint8_<quantize>.onnx or quantizing in memory if absent. RWKV-7 '
            '(mixer_body) models support output only.'
        ),
    ] = None
    file_name: Annotated[
        str | None,
        Field(
            description='For backend=onnx: ONNX filename to load, searched in the model root and then under onnx/. '
            'Defaults to onnx/model.onnx (exported in memory if absent).'
        ),
    ] = None
    provider: Annotated[
        str | None,
        Field(description='For backend=onnx: ONNX Runtime execution provider. Defaults to CPUExecutionProvider.'),
    ] = None
    export: Annotated[
        bool,
        Field(
            description='For backend=onnx: re-export the ONNX graph in memory from PyTorch weights even if a saved '
            'ONNX file exists (and quantize that fresh export when quantize is set).'
        ),
    ] = False

    def __post_init__(self) -> None:
        settings = dict.fromkeys(name for names in BACKEND_SETTINGS.values() for name in names)
        # A backend registered in GENERATION_BACKENDS after staticlm takes no setting from the command line.
        taken = BACKEND_SETTINGS.get(self.backend, ()) if self.backend is not None else ()
        stray = [name for name in settings if self._is_set(name) and name not in taken]
        if stray and self.backend is None:
            raise ValueError(f'{stray} are backend settings, which need backend')
        if stray:
            raise ValueError(
                f'{stray} are not settings of backend {self.backend}, which takes {list(taken) or "none"}'
            )

    def _is_set(self, name: str) -> bool:
        return bool(getattr(self, name) != BackendArguments.__dataclass_fields__[name].default)

    def backend_settings(self) -> dict[str, Any]:
        """The settings of `backend` that are set, as keyword arguments of its `from_pretrained`."""
        assert self.backend is not None
        return {name: getattr(self, name) for name in BACKEND_SETTINGS.get(self.backend, ()) if self._is_set(name)}


@dataclass(config=ConfigDict(extra='forbid'))
class EvalArguments(BackendArguments):
    """Model, continuation-scoring, and backend arguments for `staticlm eval` (paired with `DataArguments`).

    When `evaluator_name_or_path` is set, prompts the model with the first `prefix_length` tokens of each block,
    samples `max_new_tokens` continuation tokens at each temperature in `temperatures`, and scores the continuations
    with that separate `StaticLMForCausalLM` checkpoint.

    When `backend` is set, evaluates blocks step by step on CPU through `StaticLMGenerator` with KV or recurrent
    caching and records per-step decode latency (`decode_step_ms`) alongside cross-entropy (`ce`).
    """

    _argument_group_name: ClassVar[str] = 'eval'

    model_name_or_path: Annotated[
        str, Field(description='Path to a save_pretrained directory or Hugging Face Hub model ID to evaluate.')
    ]
    output_file: Annotated[str, Field(description='Path where the evaluation result JSON is written.')]
    # These three take the defaults of the TrainingArguments fields of the same names.
    per_device_eval_batch_size: Annotated[int, Field(ge=1, description='Number of blocks evaluated per batch.')] = 8
    bf16: Annotated[
        bool, Field(description='Evaluate under bfloat16 autocast on CUDA. Ignored on CPU and when backend is set.')
    ] = False
    bootstrap_samples: Annotated[
        int, Field(ge=1, description='Number of bootstrap resamples for 95 percent confidence intervals.')
    ] = 1000
    seed: Annotated[int, Field(description='Random seed for sampling and bootstrap resampling.')] = 42
    evaluator_name_or_path: Annotated[
        str | None,
        Field(
            description='Saved static_lm causal language model used to score continuations generated from block '
            'prefixes. When omitted, no text is generated.'
        ),
    ] = None
    prefix_length: Annotated[
        int, Field(ge=1, description='Number of prompt tokens taken from the start of each block.')
    ] = 256
    max_new_tokens: Annotated[
        int, Field(ge=2, description='Number of continuation tokens generated per block for evaluator scoring.')
    ] = 64
    # The values name metrics (sample_t1.0), so an integer from a YAML file becomes a float.
    temperatures: Annotated[
        list[Annotated[float, Field(gt=0)]],
        Field(description='Sampling temperatures evaluated when evaluator_name_or_path is set.'),
    ] = dataclasses.field(default_factory=lambda: [1.0, 0.7])
    log_level: Annotated[
        LogLevel,
        Field(
            description='Log verbosity for StaticLM and transformers (matches TrainingArguments.log_level; passive '
            'logs at info).'
        ),
    ] = 'passive'
    backend: Annotated[
        BackendName | None,
        Field(
            description='Evaluate blocks step by step on CPU through StaticLMGenerator with KV or recurrent caching '
            'instead of a full-sequence forward pass, recording mean per-step latency in decode_step_ms alongside ce.'
        ),
    ] = dataclasses.field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        # Each value names its own metrics; a repeat would add the same blocks twice to one metric.
        if len(set(self.temperatures)) != len(self.temperatures):
            raise ValueError(f'temperatures must be distinct, got {self.temperatures}')
        unused = [name for name in GENERATION_ARGUMENTS if getattr(self, name) != _eval_default(name)]
        if unused and self.evaluator_name_or_path is None:
            raise ValueError(f'{unused} only apply to generation, which needs evaluator_name_or_path')
        if self.backend is not None and any(
            getattr(self, name) != _eval_default(name)
            for name in NOT_FOR_BACKENDS
            if name in EvalArguments.__dataclass_fields__
        ):
            raise ValueError('evaluator_name_or_path does not apply with backend, which generates nothing')
        super().__post_init__()


def _eval_default(name: str) -> Any:
    field = EvalArguments.__dataclass_fields__[name]
    return field.default_factory() if field.default_factory is not dataclasses.MISSING else field.default


def import_function(reference: str, name: str) -> Callable[..., Any]:
    """The function that `reference`, `module:function`, names, imported. `name` is the field, for the messages.

    Raises:
        ValueError: `reference` is not of that form, its module does not import, or it names no callable.
    """
    module_name, colon, attribute = reference.partition(':')
    if not (colon and module_name and attribute):
        raise ValueError(f'{name} must be module:function, such as my_processors.text:restore_case; got {reference!r}')
    # Every failure is a ValueError, which pydantic reports as an error of the arguments, naming the field.
    try:
        module = importlib.import_module(module_name)
    except ModuleNotFoundError as error:
        if error.name is not None and (module_name == error.name or module_name.startswith(error.name + '.')):
            raise ValueError(
                f'{name}: no module named {error.name!r}; put the directory that holds it on PYTHONPATH'
            ) from error
        raise ValueError(f'{name}: importing {module_name} failed: {type(error).__name__}: {error}') from error
    except Exception as error:  # the user's module may raise anything while it is imported
        raise ValueError(f'{name}: importing {module_name} failed: {type(error).__name__}: {error}') from error
    missing = object()
    function = getattr(module, attribute, missing)
    if callable(function):
        return cast(Callable[..., Any], function)
    found = 'nothing' if function is missing else type(function).__name__
    raise ValueError(f'{name}: {module_name} has {found} named {attribute!r}, not a function')


@dataclass(config=ConfigDict(extra='forbid'))
class ServeArguments(BackendArguments):
    """Server bind address, concurrency limits, continuous batching, and text hook options for `staticlm serve`."""

    _argument_group_name: ClassVar[str] = 'serve'

    model_name_or_path: Annotated[
        str,
        Field(description='Causal language model to serve: a save_pretrained directory or Hugging Face Hub model ID.'),
    ]
    host: Annotated[
        str,
        Field(
            description='Bind address for the HTTP server. The server provides no authentication; place an '
            'authenticating reverse proxy in front before binding to any non-loopback address. When bound to a '
            'loopback address, requests with a non-loopback Host header are rejected.'
        ),
    ] = '127.0.0.1'
    port: Annotated[int, Field(ge=0, le=65535, description='TCP port to listen on.')] = 8000
    max_running_requests: Annotated[
        int,
        Field(
            ge=1,
            description='Maximum requests decoded concurrently on separate threads, each holding its own cache over '
            'the shared model weights; extra requests wait in arrival order. For multi-client throughput on '
            'backend=onnx without continuous_batching, set num_threads=1 and match this to CPU core count. Leave at 1 '
            'when continuous_batching is enabled.',
        ),
    ] = 1
    continuous_batching: Annotated[
        bool,
        Field(
            description='For backend=onnx: decode active requests together as a single shared batch on one thread, '
            'adding newly arrived requests between decode steps and removing finished ones. With quantize enabled, '
            'dynamic activation scaling spans the batch, so logits can vary slightly with co-batched requests.'
        ),
    ] = False
    max_batch_size: Annotated[
        int,
        Field(
            ge=1,
            description='For continuous_batching: maximum total sequences (prompts * n) decoded together per step; '
            'requests exceeding remaining capacity wait in arrival order. Must be at least max_client_batch_size.',
        ),
    ] = 32
    max_batch_wait_ms: Annotated[
        float,
        Field(
            ge=0,
            description='For continuous_batching: milliseconds the first arriving request waits for additional '
            'requests when the server is idle. Requests arriving while a batch is running join at the next step '
            'without waiting.',
        ),
    ] = 0.0
    max_concurrent_requests: Annotated[
        int,
        Field(
            ge=1,
            description='Maximum in-flight requests (running plus queued) before new requests are rejected with HTTP '
            '503. Must be at least max_running_requests.',
        ),
    ] = 512
    payload_limit: Annotated[
        int,
        Field(
            ge=1,
            description='Maximum HTTP request body size in bytes; larger bodies are rejected with HTTP 413 before '
            'parsing to bound per-request tokenization time and memory.',
        ),
    ] = 2_000_000
    max_client_batch_size: Annotated[
        int,
        Field(
            ge=1,
            description='Maximum completions (prompts * n) allowed per request; larger requests are rejected with '
            'HTTP 400.',
        ),
    ] = 32
    preprocess: Annotated[
        str | None,
        Field(
            description='Optional prompt preprocessor specified as module:function (imported from PYTHONPATH at '
            'startup). Receives each prompt string and returns the string to tokenize.'
        ),
    ] = None
    postprocess: Annotated[
        str | None,
        Field(
            description='Optional completion postprocessor specified as module:function (imported from PYTHONPATH at '
            'startup). Called as function(prompt, completion) with the raw request prompt and decoded completion '
            'text, and returns the final completion string.'
        ),
    ] = None
    add_start_token: Annotated[
        bool | None,
        Field(
            description='Prepend the tokenizer start-of-text token (such as [CLS] for potion tokenizers) to every '
            'prompt. Defaults to text_start_token_id in config.json (recorded by staticlm train); required at '
            'startup if the checkpoint lacks that field (pass true if trained with add_special_tokens=true, else '
            'false).'
        ),
    ] = None
    backend: Annotated[
        BackendName,
        Field(
            description='StaticLMGenerator backend used to run the model: torch, or onnx for faster CPU inference '
            "(requires pip install 'staticlm[onnx]')."
        ),
    ] = dataclasses.field(default='torch', kw_only=True)

    def text_processors(self) -> dict[str, Callable[..., str]]:
        """`preprocess` and `postprocess` that are set, imported, as keyword arguments of `StaticLMTextGenerator`."""
        processors: dict[str, Callable[..., str]] = {}
        for name in ('preprocess', 'postprocess'):
            if (reference := getattr(self, name)) is not None:
                fn = import_function(reference, name)
                if getattr(fn, '__module__', None) == 'staticlm.truecasing' and fn.__name__ == 'restore_case':
                    from staticlm.truecasing import _caser

                    try:
                        _caser()
                    except Exception as error:
                        raise ValueError(f'{name}: {type(error).__name__}: {error}') from error
                processors[name] = fn
        return processors

    def __post_init__(self) -> None:
        self.text_processors()
        batching_only = [
            name
            for name in ('max_batch_size', 'max_batch_wait_ms')
            if getattr(self, name) != ServeArguments.__dataclass_fields__[name].default
        ]
        if batching_only and not self.continuous_batching:
            raise ValueError(f'continuous_batching is off, and {batching_only} apply only with it')
        if self.continuous_batching:
            problems = []
            if self.backend != 'onnx':
                problems.append(f'needs backend onnx, got {self.backend}')
            if self.max_running_requests != 1:
                problems.append('max_running_requests is for the engine without it; leave it at 1')
            if self.max_batch_size < self.max_client_batch_size:
                problems.append(
                    f'max_batch_size ({self.max_batch_size}) must be at least max_client_batch_size '
                    f'({self.max_client_batch_size}), or a large request would never fit'
                )
            if problems:
                raise ValueError('continuous_batching: ' + '; '.join(problems))
        if self.max_concurrent_requests < self.max_running_requests:
            raise ValueError(
                f'max_concurrent_requests ({self.max_concurrent_requests}) must be at least max_running_requests '
                f'({self.max_running_requests})'
            )
        super().__post_init__()


@dataclass(config=ConfigDict(extra='forbid'))
class TokenizeArguments:
    """Input text file, tokenizer, block length, and output directory arguments for `staticlm tokenize`."""

    _argument_group_name: ClassVar[str] = 'tokenize'

    text_file: Annotated[
        str,
        Field(
            description=f'Input text file to tokenize into blocks, with extension in {sorted(FILE_BUILDERS)} (local '
            'path or hf:// URI downloaded into cache_dir). Reads the text column, or the first column when no text '
            'column exists.'
        ),
    ]
    static_model_name_or_path: Annotated[
        str, Field(description='Static model (Hub ID or local directory) whose tokenizer segments text_file.')
    ]
    output_dir: Annotated[
        str,
        Field(
            description='Destination directory for pre-tokenized blocks (consumed by train_blocks and '
            'validation_blocks). Must be non-existent or empty.'
        ),
    ]
    cache_dir: Annotated[
        str,
        Field(
            description='Scratch directory for intermediate datasets Arrow files (around 15 bytes per token) and '
            'tokenizer/hf:// downloads; place on fast local storage. Leaves global datasets and Hub caches untouched.'
        ),
    ]
    block_size: Annotated[
        int, Field(ge=1, description='Tokens per block (must match block_size of downstream train/eval runs).')
    ]
    static_model_revision: Annotated[
        str | None, Field(description='Hub branch, tag, or commit hash for static_model_name_or_path.')
    ] = None
    add_special_tokens: Annotated[
        bool,
        Field(description='Insert tokenizer boundary tokens around each document (matches staticlm train).'),
    ] = True
    append_eos_token: Annotated[
        bool,
        Field(
            description='Append tokenizer.eos_token_id after each document (matches staticlm train; recorded in '
            'token_blocks.json).'
        ),
    ] = False
    keep_linebreaks: Annotated[
        bool, Field(description='Preserve line breaks when reading a .txt file (one document per line).')
    ] = True
    preprocessing_num_workers: Annotated[
        int | None,
        Field(
            ge=1,
            description='Number of worker processes for tokenizing and grouping texts; each worker processes a '
            'contiguous shard, matching staticlm train with the same worker count.',
        ),
    ] = None


class ParsedArguments(NamedTuple):
    """What `parse_arguments` returns: the three dataclasses."""

    model_args: ModelArguments
    data_args: DataTrainingArguments
    training_args: StaticLMTrainingArguments


TRAIN_GROUPS: dict[str, type[Any]] = {
    'model': ModelArguments,
    'data': DataTrainingArguments,
    'training': StaticLMTrainingArguments,
}
"""The argument groups of `staticlm train`. An error of a check across a group's arguments names the group by its
key."""
EVAL_GROUPS: dict[str, type[Any]] = {'eval': EvalArguments, 'data': DataArguments}
"""The groups of `staticlm eval`."""
SERVE_GROUPS: dict[str, type[Any]] = {'serve': ServeArguments}
"""The group of `staticlm serve`."""
TOKENIZE_GROUPS: dict[str, type[Any]] = {'tokenize': TokenizeArguments}
"""The group of `staticlm tokenize`."""


class ArgumentsError(ValueError):
    """Every problem found in the given arguments, one per line, each named by its argument, or by its group in
    parentheses for a check across the group's arguments."""

    def __init__(self, problems: list[str]) -> None:
        super().__init__('invalid arguments\n' + '\n'.join(f'  {problem}' for problem in problems))
        self.problems = problems


def argument_parser(
    dataclass_types: Iterable[type[Any]], prog: str | None = None, usage: str = '%(prog)s [CONFIG] [--flag value ...]'
) -> HfArgumentParser:
    """`HfArgumentParser` over the groups, with the `description` of each pydantic field as its help, the defaults
    and the usage `usage`, formatted by rich-argparse. A group whose class sets
    `_argument_group_name` gets its own heading.

    Build the parser of argument groups with this function. `HfArgumentParser` reads a field's help from
    `metadata['help']` only, and rewrites `dataclasses.Field.type` in place (`dict | str | None` to `str`,
    `Annotated[...]` to the bare type), also on the fields that `TrainingArguments` and a pydantic dataclass share
    with their subclasses; this function sets the types back once the parser is built. A subclass defined after a
    plain `HfArgumentParser` has run would inherit the rewritten types and lose their constraints.
    """
    types = list(dataclass_types)
    try:
        parser = HfArgumentParser(
            [DataClassType(cls) for cls in types],
            prog=prog,
            # Unset, argparse lists all the flags of the groups in the usage line.
            usage=usage,
            formatter_class=_HelpFormatter,
        )
    finally:
        for cls in types:
            _declare_types(cls)
    descriptions = {
        name: info.description
        for cls in types
        for name, info in getattr(cls, '__pydantic_fields__', {}).items()
        if info.description
    }
    for action in parser._actions:
        if action.dest in descriptions:
            action.help = descriptions[action.dest]
    return parser


def _declare_types(cls: type[Any]) -> None:
    """Set every `dataclasses.Field.type` of `cls` back to its annotation, which no `HfArgumentParser` rewrites, so
    that a `TypeAdapter` validates the declared types whichever parsers were built before."""
    hints = typing.get_type_hints(cls, include_extras=True)
    for f in dataclasses.fields(cls):
        f.type = hints[f.name]


def _field_names(cls: type[Any]) -> set[str]:
    return {f.name for f in dataclasses.fields(cls) if f.init}


def read_arguments(parser: HfArgumentParser, argv: list[str]) -> dict[str, Any]:
    """Read `[CONFIG] [--flag value ...]` into one mapping from argument name to value, for
    `validate_arguments`.

    `CONFIG` is a flat YAML (`.yaml`, `.yml`), JSON (`.json`) or TOML (`.toml`) mapping from argument name to
    value, read by its suffix. Flags override its values. A file that cannot be read or parsed or holds no mapping,
    and a key that is no field of the parser's dataclasses, are an `ArgumentsError`; argparse exits on an unknown or
    malformed flag.

    Returns:
        The arguments as given, without the defaults.
    """
    suffix = Path(argv[0]).suffix if argv else ''
    config_file = argv[0] if suffix in CONFIG_FILE_LOADERS else None
    given: dict[str, Any] = {}
    if config_file is not None:
        try:
            given = CONFIG_FILE_LOADERS[suffix](Path(config_file).read_text(encoding='utf-8'))
        except OSError as error:
            raise ArgumentsError([f'{config_file}: cannot read it: {error}']) from error
        except (yaml.YAMLError, json.JSONDecodeError, tomllib.TOMLDecodeError) as error:
            raise ArgumentsError([f'{config_file}: cannot parse it: {error}']) from error
        if not isinstance(given, dict):
            raise ArgumentsError([f'{config_file}: must hold a mapping of argument names to values'])
        known = set().union(*(_field_names(cls) for cls in parser.dataclass_types))
        unknown = sorted(given.keys() - known)
        if unknown:
            raise ArgumentsError([_unknown(key, known) for key in unknown])
        argv = argv[1:]
    if not {'-h', '--help'} & set(argv):
        # The flags must come out of argparse alone, so that the file's values only yield to flags actually given.
        for action in parser._actions:
            action.default, action.required = argparse.SUPPRESS, False
    return given | vars(parser.parse_args(argv))


def _unknown(key: str, known: set[str]) -> str:
    # A high cutoff, so that an argument of the other command gets no unrelated suggestion.
    near = difflib.get_close_matches(key, known, n=1, cutoff=0.8)
    return f'{key}: unknown argument' + (f'; did you mean {near[0]}?' if near else '')


def validate_arguments(groups: Mapping[str, type[Any]], given: Mapping[str, Any]) -> list[Any]:
    """Build each group's dataclass from the given values of its fields, with pydantic in its lax mode (a YAML
    `'1e-3'` is the float 0.001, `'false'` the bool `False`), and run its `__post_init__`. A bool given for an int or
    a float, which the lax mode would read as 1 or 0, is an error.

    Raises:
        ArgumentsError: Every problem of every group. A group's `__post_init__` runs only once its fields are valid.
        AssertionError: An assertion in a `__post_init__` failed, a bug rather than a wrong argument.
    """
    built, problems = [], []
    for group, cls in groups.items():
        names = _field_names(cls)
        values = {name: value for name, value in given.items() if name in names}
        _declare_types(cls)
        hints = typing.get_type_hints(cls)
        booleans = [
            f'{name}: a bool is not a number (got {value!r})'
            for name, value in values.items()
            if _bool_for_number(hints[name], value)
        ]
        if booleans:
            problems += booleans
            continue
        try:
            built.append(TypeAdapter(cls).validate_python(values))
        except ValidationError as error:
            details = error.errors(include_url=False)
            for detail in details:
                if detail['type'] == 'assertion_error':
                    raise detail['ctx']['error'] from error
            problems += [_problem(group, detail) for detail in details]
    if problems:
        raise ArgumentsError(problems)
    return built


def _bool_for_number(hint: Any, value: Any) -> bool:
    """Whether `value` holds a bool where `hint`, an int, a float, a list of either or their `| None` forms, wants a
    number."""
    args = [arg for arg in typing.get_args(hint) if arg is not type(None)]
    if typing.get_origin(hint) in (typing.Union, UnionType) and len(args) == 1:
        hint = args[0]
    if typing.get_origin(hint) is list:
        return isinstance(value, list) and any(_bool_for_number(typing.get_args(hint)[0], item) for item in value)
    return hint in (int, float) and isinstance(value, bool)


def _problem(group: str, details: ErrorDetails) -> str:
    where = '.'.join(str(part) for part in details['loc']) or f'({group})'
    raised = details.get('ctx', {}).get('error')  # what a __post_init__ raised
    if raised is not None:
        return f'{where}: {raised}'
    if details['type'] == 'missing':
        return f'{where}: {details["msg"]}'
    return f'{where}: {details["msg"]} (got {details["input"]!r})'


def parse_arguments(
    argv: list[str], groups: Mapping[str, type[Any]] = TRAIN_GROUPS, prog: str | None = None
) -> ParsedArguments:
    """Parse `[CONFIG] [--flag value ...]` into the three argument dataclasses of `staticlm train`, as
    `read_arguments` reads them and `validate_arguments` builds them. `groups` can replace a group by a subclass;
    `prog` names the command in the help."""
    given = read_arguments(argument_parser(groups.values(), prog), argv)
    if 'global_batch_size' in given and 'per_device_train_batch_size' in given:
        raise ArgumentsError(['(training): set global_batch_size or per_device_train_batch_size, not both'])
    model_args, data_args, training_args = validate_arguments(groups, given)
    return ParsedArguments(model_args, data_args, training_args)


def parse_eval_arguments(
    argv: list[str],
    groups: Mapping[str, type[Any]] = EVAL_GROUPS,
    generation_arguments: Iterable[str] = GENERATION_ARGUMENTS,
    prog: str | None = None,
) -> tuple[EvalArguments, DataArguments]:
    """Parse `[CONFIG] [--flag value ...]` into `EvalArguments` and `DataArguments`, as `parse_arguments` does
    for `staticlm train`.

    Setting one of `generation_arguments` without `evaluator_name_or_path` is an error, since nothing would be
    generated, and so is setting one of `NOT_FOR_BACKENDS` with `backend`, or data without
    `DataArguments.dataset_name`, `DataArguments.validation_file` or `DataArguments.validation_blocks`.
    """
    given = read_arguments(argument_parser(groups.values(), prog), argv)
    problems = []
    unused = [name for name in generation_arguments if name in given]
    if unused and given.get('evaluator_name_or_path') is None:
        problems.append(f'(eval): {unused} only apply to generation, which needs evaluator_name_or_path')
    not_for_backend = [name for name in NOT_FOR_BACKENDS if name in given]
    if not_for_backend and given.get('backend') is not None:
        problems.append(f'(eval): {not_for_backend} do not apply with backend, which scores the blocks alone')
    if all(given.get(name) is None for name in ('dataset_name', 'validation_file', 'validation_blocks')):
        problems.append('(data): set dataset_name, validation_file or validation_blocks')
    if problems:
        raise ArgumentsError(problems)
    args, data_args = validate_arguments(groups, given)
    return args, data_args


def parse_serve_arguments(
    argv: list[str], groups: Mapping[str, type[Any]] = SERVE_GROUPS, prog: str | None = None
) -> ServeArguments:
    """Parse `[MODEL | CONFIG] [--flag value ...]` into `ServeArguments`, as `parse_arguments` does for
    `staticlm train`. A first argument that is neither a flag nor a config file, by its suffix, is the model."""
    if argv and not argv[0].startswith('-') and Path(argv[0]).suffix not in CONFIG_FILE_LOADERS:
        argv = ['--model_name_or_path', *argv]
    parser = argument_parser(groups.values(), prog, usage='%(prog)s [MODEL | CONFIG] [--flag value ...]')
    (args,) = validate_arguments(groups, read_arguments(parser, argv))
    return args


def parse_tokenize_arguments(
    argv: list[str], groups: Mapping[str, type[Any]] = TOKENIZE_GROUPS, prog: str | None = None
) -> TokenizeArguments:
    """Parse `[CONFIG] [--flag value ...]` into `TokenizeArguments`, as `parse_arguments` does for `staticlm train`."""
    (args,) = validate_arguments(groups, read_arguments(argument_parser(groups.values(), prog), argv))
    return args


def eval_log_level(args: EvalArguments) -> int:
    """The `logging` level of `args.log_level`: info for passive, as `TrainingArguments` has on the main process."""
    level = trainer_log_levels[args.log_level]
    return logging.INFO if level == -1 else level


def config_schema(groups: Mapping[str, type[Any]], title: str) -> dict[str, Any]:
    """The JSON Schema of a config file of `groups`: one flat mapping of their fields, no other key, each field with
    its type, default and description (a `TrainingArguments` field's help).

    No field is required, since flags can give the ones a file leaves out. The schema checks the types strictly: a
    value that `validate_arguments` converts, such as the YAML string `'1e-3'` for a float, fails it.
    """
    properties: dict[str, Any] = {}
    definitions: dict[str, Any] = {}
    for cls in groups.values():
        _declare_types(cls)
        schema = TypeAdapter(cls).json_schema()
        helps: dict[str, str] = {f.name: f.metadata['help'] for f in dataclasses.fields(cls) if 'help' in f.metadata}
        for f in dataclasses.fields(cls):
            if f.name in schema['properties'] and f.default_factory is not dataclasses.MISSING:
                # pydantic leaves out a default that a factory makes.
                schema['properties'][f.name].setdefault('default', to_jsonable_python(f.default_factory()))
        for name, field_schema in schema['properties'].items():
            if 'description' not in field_schema and name in helps:
                # argparse formats the help with %, so a literal % is written %%.
                field_schema['description'] = helps[name].replace('%%', '%')
            properties[name] = field_schema
        definitions |= schema.get('$defs', {})
    return {
        '$schema': 'https://json-schema.org/draft/2020-12/schema',
        'title': title,
        'type': 'object',
        'properties': properties,
        'additionalProperties': False,
        '$defs': definitions,
    }
