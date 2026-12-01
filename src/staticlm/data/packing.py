"""Packing: whole documents in rows of at most `block_size` tokens, kept apart in attention.

Adapted from MIREI's `packing.py` (https://github.com/iamtatsuki05/MIREI, MIT License).

`trl.data_utils.pack_dataset` packs the tokenized documents by best fit decreasing and records each row's document
lengths in `seq_lengths`. The collators turn those lengths into `document_ids`, each token's document within its row,
and `StaticLMModel.forward` turns them into positions that restart at 0 with each document and a 4D attention mask,
on the model's device and in its dtype, that keeps each token within its own document.

MIREI passes a decoder the restarting `position_ids` alone, from which transformers derives the packed mask, and turns
off the key and value cache (`use_cache=False`) so that it does. transformers skips that derivation whenever the model
holds a cache, which GPT-2 builds by default even in training, and an encoder such as BERT never derives it. The
boundaries are therefore given explicitly, so that they do not depend on the cache settings, and only to the model
that reads them: a transformers Transformer would drop an unknown `document_ids` keyword without a word.
"""

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import pyarrow.compute as pc
import torch
from datasets import Dataset
from transformers import DataCollatorForLanguageModeling, PreTrainedTokenizerBase

logger = logging.getLogger(__name__)

TRL_REQUIREMENT = 'trl>=1.19.0'
"""The trl of the `packing` extra in pyproject.toml."""
SEQ_LENGTHS = 'seq_lengths'
"""Column of the packed rows that holds the lengths of their documents."""
PACKING_STRATEGIES = ('bfd_split', 'bfd')
"""`trl.data_utils.pack_dataset` strategies that keep the documents apart: `bfd_split` packs the rest of a document
longer than a row as further documents, `bfd` cuts it off. trl's third, `wrapped`, cuts the concatenation as
`group_texts` does without packing."""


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


def _segment_lengths(example: Mapping[str, Any]) -> list[int]:
    lengths, total = list(example[SEQ_LENGTHS]), len(example['input_ids'])
    if sum(lengths) != total:
        raise ValueError(f'seq_lengths {lengths} do not add up to the {total} tokens of the row')
    return lengths


def _packed_batch(examples: Sequence[Mapping[str, Any]], pad_token_id: int) -> dict[str, torch.Tensor]:
    """`input_ids` right-padded to the longest row, and `document_ids`: each token's document within its row, -1 for
    the padding, which `StaticLMModel` treats as one more document so that no real token attends to it."""
    length = max(len(example['input_ids']) for example in examples)
    input_ids = torch.full((len(examples), length), pad_token_id, dtype=torch.long)
    document_ids = torch.full_like(input_ids, -1)
    for row, example in enumerate(examples):
        lengths = _segment_lengths(example)
        input_ids[row, : sum(lengths)] = torch.as_tensor(example['input_ids'])
        document_ids[row, : sum(lengths)] = torch.repeat_interleave(torch.arange(len(lengths)), torch.tensor(lengths))
    return {'input_ids': input_ids, 'document_ids': document_ids}


def _pad_token_id(tokenizer: PreTrainedTokenizerBase) -> int:
    if tokenizer.pad_token_id is None:
        raise ValueError(f'packing pads rows with the pad token, which the tokenizer {type(tokenizer).__name__} lacks')
    return int(tokenizer.pad_token_id)


@dataclass
class PackedCausalLMCollator:
    """Batch packed rows for a causal language model: `_packed_batch` and `labels`.

    The labels are the `input_ids`, with -100 at the padding and, with `mask_document_starts`, at the first token of
    every document, which the last token of the previous document would otherwise be scored on predicting.

    Only a `static_lm` model reads `document_ids`. Any other model drops them without a word and attends across the
    documents of a row.

    Raises:
        ValueError: The tokenizer has no pad token.
    """

    tokenizer: PreTrainedTokenizerBase
    mask_document_starts: bool = True

    def __post_init__(self) -> None:
        self._pad_token_id = _pad_token_id(self.tokenizer)

    def __call__(self, examples: Sequence[Mapping[str, Any]]) -> dict[str, torch.Tensor]:
        batch = _packed_batch(examples, self._pad_token_id)
        documents = batch['document_ids']
        labels = batch['input_ids'].masked_fill(documents < 0, -100)
        if self.mask_document_starts:
            labels[:, 0] = -100
            labels[:, 1:].masked_fill_(documents[:, 1:] != documents[:, :-1], -100)
        batch['labels'] = labels
        return batch


@dataclass
class PackedMaskedLMCollator:
    """Batch packed rows for a masked language model: `_packed_batch`, with tokens masked and labelled by
    `DataCollatorForLanguageModeling`, which finds the special tokens (padding among them) through the tokenizer and
    never masks them.

    Only a `static_lm` model reads `document_ids`. Any other model drops them without a word and attends across the
    documents of a row.

    Raises:
        ValueError: The tokenizer has no pad token.
    """

    tokenizer: PreTrainedTokenizerBase
    mlm_probability: float = 0.15
    _masker: DataCollatorForLanguageModeling = field(init=False)

    def __post_init__(self) -> None:
        self._pad_token_id = _pad_token_id(self.tokenizer)
        self._masker = DataCollatorForLanguageModeling(self.tokenizer, mlm=True, mlm_probability=self.mlm_probability)

    def __call__(self, examples: Sequence[Mapping[str, Any]]) -> dict[str, torch.Tensor]:
        batch = _packed_batch(examples, self._pad_token_id)
        batch['input_ids'], batch['labels'] = self._masker.torch_mask_tokens(batch['input_ids'])
        return batch
