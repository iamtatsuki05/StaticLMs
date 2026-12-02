"""Text cut into blocks of tokens, as transformers' `run_clm.py` and `run_mlm.py` (v4.55.0) prepare it.

The texts are read with `datasets.load_dataset`, tokenized with the model's tokenizer (which puts its special tokens
around every text), concatenated and cut into blocks of `block_size` tokens (`group_texts`), or with `packing`, packed
whole into rows of at most `block_size` tokens (`pack_documents`), which the collators of `staticlm.data_collator`
batch. Both `datasets.map` steps cache their result in the `datasets` cache (`HF_DATASETS_CACHE`), except with
`streaming`.
"""

import logging
from dataclasses import dataclass, field
from functools import partial
from itertools import chain
from typing import Any, Literal

import pyarrow.compute as pc
from datasets import Dataset, Features, IterableDataset, List, Value, load_dataset
from transformers import PreTrainedTokenizerBase
from transformers.utils.versions import require_version

from staticlm.data_collator import PACKING_STRATEGIES, TRL_REQUIREMENT
from staticlm.parquet import SynchronousParquet

logger = logging.getLogger(__name__)

type Split = Literal['train', 'validation']
type TextDataset = Dataset | IterableDataset

FILE_BUILDERS = {'txt': 'text', 'csv': 'csv', 'json': 'json', 'parquet': 'parquet'}
"""File extension -> `datasets` builder that reads it."""


def _extension(path: str) -> str:
    return path.rsplit('.', 1)[-1]


@dataclass
class DataArguments:
    """The text a model is scored on, and how it is cut into blocks. `staticlm-train` adds the training data."""

    dataset_name: str | None = field(
        default=None,
        metadata={
            'help': 'Dataset passed to datasets.load_dataset: a Hub id such as Salesforce/wikitext, or a local '
            'directory. Not combined with train_file or validation_file.'
        },
    )
    dataset_config_name: str | None = field(
        default=None, metadata={'help': 'Configuration of dataset_name, such as wikitext-103-raw-v1.'}
    )
    validation_file: str | None = field(
        default=None,
        metadata={
            'help': f'Text file to score on, with an extension in {sorted(FILE_BUILDERS)}; local, or an hf:// path. '
            'The column text is read, or the first column if there is none.'
        },
    )
    validation_split_percentage: int = field(
        default=5,
        metadata={
            'help': 'When the data has no validation split, the first this many percent of the train split are '
            'scored on and the rest is trained on.'
        },
    )
    keep_linebreaks: bool = field(
        default=True, metadata={'help': 'Keep the line breaks of .txt files (one text per line).'}
    )
    add_special_tokens: bool = field(
        default=True,
        metadata={
            'help': 'Put the special tokens of the tokenizer around every text ([CLS] and [SEP] for the potion '
            'tokenizers), so that a model sees where a text starts and ends, as run_clm.py does. false keeps the '
            'text tokens only. Score a model with the setting it was trained with.'
        },
    )
    block_size: int | None = field(
        default=None,
        metadata={
            'help': 'Tokens per block. Defaults to, and must not exceed, the max_position_embeddings of the '
            "model's Transformer."
        },
    )
    max_eval_samples: int | None = field(
        default=None,
        metadata={
            'help': 'Score only this many blocks, the first ones of the validation data. With packing, the first '
            'rows, which hold the longest texts of the first batches of 1,000 texts.'
        },
    )
    streaming: bool = field(
        default=False,
        metadata={
            'help': 'Read and tokenize the texts while iterating, without writing the datasets cache. Training then '
            'reads the blocks in file order and needs max_steps.'
        },
    )
    preprocessing_num_workers: int | None = field(
        default=None, metadata={'help': 'Processes that tokenize and group the texts (datasets.map num_proc).'}
    )
    overwrite_cache: bool = field(
        default=False, metadata={'help': 'Tokenize and group again instead of reading the datasets cache.'}
    )
    packing: bool = field(
        default=False,
        metadata={
            'help': 'Pack whole texts into rows of at most block_size tokens instead of cutting their concatenation '
            'into blocks, and let a token attend only to the tokens of its own text. Needs trl '
            "1.19 or later (pip install 'staticlm[packing]') and a static_lm model whose Transformer attends to the "
            'whole sequence in every layer (GPT-2, BERT; not ModernBERT).'
        },
    )
    packing_strategy: str = field(
        default='bfd_split',
        metadata={
            'help': f'Packing strategy of trl.data_utils.pack_dataset, from {list(PACKING_STRATEGIES)}: bfd_split '
            'packs the rest of a text longer than block_size as further texts, bfd cuts it off (48 percent of the '
            'tokens of FineWeb at block_size 512).'
        },
    )
    packing_mask_document_starts: bool = field(
        default=True,
        metadata={
            'help': 'With packing, leave the first token of every text out of the causal language model loss, '
            'instead of scoring the last token of the text before it on predicting it.'
        },
    )

    def __post_init__(self) -> None:
        files = self.data_files()
        if self.dataset_name is not None and files:
            raise ValueError(f'set dataset_name or data files, not both: got {self.dataset_name!r} and {files}')
        for path in files.values():
            if _extension(path) not in FILE_BUILDERS:
                raise ValueError(f'{path} must end in one of {sorted(FILE_BUILDERS)}')
        if len({_extension(path) for path in files.values()}) > 1:
            raise ValueError(f'the data files are read by one datasets builder, so need one extension: {files}')
        if not 0 < self.validation_split_percentage < 100:
            raise ValueError(f'validation_split_percentage must be in 1..99, got {self.validation_split_percentage}')
        for name in ('block_size', 'max_eval_samples', 'preprocessing_num_workers'):
            if getattr(self, name) is not None and getattr(self, name) < 1:
                raise ValueError(f'{name} must be positive, got {getattr(self, name)}')
        if self.streaming and (self.preprocessing_num_workers is not None or self.overwrite_cache):
            raise ValueError(
                'streaming tokenizes while iterating, so preprocessing_num_workers and overwrite_cache do not apply'
            )
        self._check_packing()

    def _check_packing(self) -> None:
        if not self.packing:
            for name in ('packing_strategy', 'packing_mask_document_starts'):
                if getattr(self, name) != getattr(DataArguments, name):
                    raise ValueError(f'{name} applies only with packing=true')
            return
        if self.packing_strategy not in PACKING_STRATEGIES:
            raise ValueError(
                f'packing_strategy must be one of {list(PACKING_STRATEGIES)}, got {self.packing_strategy!r}'
            )
        if self.streaming:
            raise ValueError('packing needs the whole dataset to pack, so it cannot be combined with streaming')
        try:
            require_version(TRL_REQUIREMENT)
        except ImportError as error:
            raise ImportError(f"packing needs {TRL_REQUIREMENT}: pip install 'staticlm[packing]'") from error

    def data_files(self) -> dict[str, str]:
        """The files given, by split."""
        return {} if self.validation_file is None else {'validation': self.validation_file}


def load_raw_dataset(args: DataArguments, split: Split) -> TextDataset:
    """One split of the texts, as `run_clm.py` loads them.

    Without a validation split in the data, the first `validation_split_percentage` percent of the train split are
    the validation split and the rest is the train split.

    Raises:
        ValueError: With `streaming` and no validation split. `run_clm.py` then holds out rows by their index in the
            stream, which each dataloader worker counts from 0 for its own shards, so training and evaluation
            would disagree on which rows are held out.
    """
    files = args.data_files()
    kwargs: dict[str, Any] = {'streaming': args.streaming}
    if args.dataset_name is not None:
        load = partial(load_dataset, args.dataset_name, args.dataset_config_name, **kwargs)
        splits = load()
        if 'validation' in splits:
            return splits[split]
    else:
        builder = FILE_BUILDERS[_extension(next(iter(files.values())))]
        if builder == 'text':
            kwargs['keep_linebreaks'] = args.keep_linebreaks
        if 'validation' in files:
            # Each split from its own file only: run_clm.py loads both, and FineWeb's validation file is as large as
            # its training file.
            if builder == 'parquet' and args.streaming:
                return SynchronousParquet(data_files={split: files[split]}).as_streaming_dataset(split=split)
            return load_dataset(builder, data_files={split: files[split]}, split=split, **kwargs)
        load = partial(load_dataset, builder, data_files=files, **kwargs)
    if args.streaming:
        raise ValueError(
            'streaming needs data with a validation split: set validation_file, or stream a dataset_name that has one'
        )
    percent = args.validation_split_percentage
    return load(split=f'train[:{percent}%]' if split == 'validation' else f'train[{percent}%:]')


def resolve_block_size(block_size: int | None, max_position_embeddings: int) -> int:
    """`block_size`, or the model's `max_position_embeddings` when it is not set."""
    if block_size is None:
        return max_position_embeddings
    if block_size > max_position_embeddings:
        raise ValueError(
            f'block_size {block_size} exceeds the max_position_embeddings of the model ({max_position_embeddings})'
        )
    return block_size


def group_texts(examples: dict[str, list[list[int]]], block_size: int, labels: bool) -> dict[str, list[list[int]]]:
    """`run_clm.py`'s `group_texts`: concatenate the texts of a batch and cut them into blocks of `block_size`.

    The tokens after the last full block of the batch are dropped. With `labels`, each block's labels are a copy of
    its `input_ids` (the causal language model shifts them itself).
    """
    concatenated = {key: list(chain(*values)) for key, values in examples.items()}
    total_length = len(concatenated['input_ids']) // block_size * block_size
    result = {
        key: [ids[i : i + block_size] for i in range(0, total_length, block_size)] for key, ids in concatenated.items()
    }
    if labels:
        result['labels'] = result['input_ids'].copy()
    return result


def _token_count(rows: Dataset) -> int:
    lengths = pc.list_value_length(rows.with_format('arrow')['input_ids'])
    return int(pc.sum(lengths).as_py() or 0)


def pack_documents(documents: Dataset, block_size: int, strategy: str, map_kwargs: dict[str, Any]) -> Dataset:
    """Pack tokenized documents (`input_ids` alone) into rows of at most `block_size` tokens.

    Each row holds `input_ids` and `seq_lengths`, the lengths of its documents in order. Documents are packed within
    each `datasets.map` batch of 1,000. Logs how many tokens `bfd` cut off and how full the rows are.
    """
    from trl.data_utils import pack_dataset

    rows = pack_dataset(documents, block_size, strategy=strategy, map_kwargs=map_kwargs)
    tokens, kept = _token_count(documents), _token_count(rows)
    logger.info(
        f'packed {len(documents)} documents ({tokens} tokens) into {len(rows)} rows of at most {block_size} tokens '
        f'(strategy={strategy}); cut {tokens - kept} tokens ({100 * (tokens - kept) / max(tokens, 1):.2f}%) off '
        f'documents longer than a row; the rows are {100 * kept / max(len(rows) * block_size, 1):.2f}% full'
    )
    return rows


def mean_row_length(rows: Dataset) -> float:
    """Mean number of tokens of the packed `rows`, padding not counted."""
    return _token_count(rows) / len(rows)


def tokenize_into_blocks(
    raw: TextDataset, tokenizer: PreTrainedTokenizerBase, block_size: int, args: DataArguments, labels: bool
) -> TextDataset:
    """Tokenize every non-empty text of `raw` and cut the tokens into blocks of `block_size` (`group_texts`).

    Each block holds `input_ids` and, with `labels`, `labels`, both declared as lists of exactly `block_size` ids.
    With `args.packing`, the texts are packed instead (`pack_documents`): each row holds
    `input_ids` and `seq_lengths`, and the packed collators make the labels.
    """
    if args.packing and labels:
        raise ValueError('packed rows hold no labels: the packed collators make the labels')
    # A stream may learn its columns only from its first row.
    column_names = list(raw.features or next(iter(raw)))
    text_column_name = 'text' if 'text' in column_names else column_names[0]
    # datasets keys its cache by what the function reads, so it reads this setting alone, not all of `args`.
    add_special_tokens = args.add_special_tokens

    def tokenize_function(examples: dict[str, list[str]]) -> dict[str, list[list[int]]]:
        # An empty or blank line would add a block of special tokens only. The model reads input_ids and labels, so
        # the tokenizer's attention_mask and token_type_ids are not kept.
        texts = [text for text in examples[text_column_name] if text.strip()]
        return dict(
            tokenizer(
                texts,
                add_special_tokens=add_special_tokens,
                return_attention_mask=False,
                return_token_type_ids=False,
            )
        )

    block = List(Value('int32'), length=block_size)
    features = Features({'input_ids': block, 'labels': block} if labels else {'input_ids': block})
    map_kwargs: dict[str, Any] = {}
    if not args.streaming:
        map_kwargs = {'num_proc': args.preprocessing_num_workers, 'load_from_cache_file': not args.overwrite_cache}
    tokenized = raw.map(tokenize_function, batched=True, remove_columns=column_names, **map_kwargs)
    if args.packing:
        assert isinstance(tokenized, Dataset)  # packing refuses streaming
        return pack_documents(tokenized, block_size, args.packing_strategy, map_kwargs)
    return tokenized.map(
        partial(group_texts, block_size=block_size, labels=labels), batched=True, features=features, **map_kwargs
    )


def first_blocks(blocks: TextDataset, count: int | None) -> TextDataset:
    """The first `count` blocks (all with `None`), as `max_train_samples` and `max_eval_samples` take them."""
    if count is None:
        return blocks
    return blocks.take(count if isinstance(blocks, IterableDataset) else min(count, len(blocks)))
