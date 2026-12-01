"""Packing: whole documents in rows of at most `block_size` tokens, kept apart in attention by the collators.

Adapted from MIREI's `packing.py` (https://github.com/iamtatsuki05/MIREI, MIT License).

`trl.data_utils.pack_dataset` packs the tokenized documents by best fit decreasing and records each row's document
lengths in `seq_lengths`. The collators turn those lengths into what every Transformer staticlm builds reads alike:
`position_ids` that restart at 0 for each document, and a `(B, 1, T, T)` additive `attention_mask` (0 where a token
may attend, the float32 minimum elsewhere) that lets a token attend only within its own document, causally for the
causal language model. transformers passes a 4D mask to the attention as it is.

A 4D mask rather than the `position_ids` alone, from which transformers derives a packed mask for some models: that
derivation is skipped whenever the model holds a key and value cache, which GPT-2 builds by default (`use_cache`) even
in training, and it is never made for the bidirectional mask of an encoder such as BERT. A boolean 4D mask would be
added to the scores, not applied, by the eager attention.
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


def _packed_batch(
    examples: Sequence[Mapping[str, Any]], pad_token_id: int, causal: bool
) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    """`input_ids` right-padded to the longest row, `position_ids` and the 4D `attention_mask`; and where the padding
    is.

    Padding is a document of its own at position 0, so that no real token attends to it and each padding token still
    attends to something (a row of the float32 minimum alone would give NaN).
    """
    length = max(len(example['input_ids']) for example in examples)
    input_ids = torch.full((len(examples), length), pad_token_id, dtype=torch.long)
    position_ids = torch.zeros_like(input_ids)
    documents = torch.full_like(input_ids, -1)
    for row, example in enumerate(examples):
        start = 0
        for document, size in enumerate(_segment_lengths(example)):
            position_ids[row, start : start + size] = torch.arange(size)
            documents[row, start : start + size] = document
            start += size
        input_ids[row, :start] = torch.as_tensor(example['input_ids'])
    allowed = documents[:, :, None] == documents[:, None, :]
    if causal:
        allowed &= torch.ones(length, length, dtype=torch.bool).tril()
    attention_mask = torch.zeros(allowed.shape).masked_fill_(~allowed, torch.finfo(torch.float32).min)
    batch = {'input_ids': input_ids, 'position_ids': position_ids, 'attention_mask': attention_mask[:, None]}
    return batch, documents < 0


def _pad_token_id(tokenizer: PreTrainedTokenizerBase) -> int:
    if tokenizer.pad_token_id is None:
        raise ValueError(f'packing pads rows with the pad token, which the tokenizer {type(tokenizer).__name__} lacks')
    return int(tokenizer.pad_token_id)


@dataclass
class PackedCausalLMCollator:
    """Batch packed rows for a causal language model: `_packed_batch` and `labels`.

    The labels are the `input_ids`, with -100 at the padding and, with `mask_document_starts`, at the first token of
    every document, which the last token of the previous document would otherwise be scored on predicting.
    """

    tokenizer: PreTrainedTokenizerBase
    mask_document_starts: bool = True

    def __call__(self, examples: Sequence[Mapping[str, Any]]) -> dict[str, torch.Tensor]:
        batch, padding = _packed_batch(examples, _pad_token_id(self.tokenizer), causal=True)
        labels = batch['input_ids'].masked_fill(padding, -100)
        if self.mask_document_starts:
            labels.masked_fill_(batch['position_ids'] == 0, -100)
        batch['labels'] = labels
        return batch


@dataclass
class PackedMaskedLMCollator:
    """Batch packed rows for a masked language model: `_packed_batch`, with tokens masked and labelled by
    `DataCollatorForLanguageModeling`, which finds the special tokens (padding among them) through the tokenizer and
    never masks them."""

    tokenizer: PreTrainedTokenizerBase
    mlm_probability: float = 0.15
    _masker: DataCollatorForLanguageModeling = field(init=False)

    def __post_init__(self) -> None:
        self._masker = DataCollatorForLanguageModeling(self.tokenizer, mlm=True, mlm_probability=self.mlm_probability)

    def __call__(self, examples: Sequence[Mapping[str, Any]]) -> dict[str, torch.Tensor]:
        batch, _ = _packed_batch(examples, _pad_token_id(self.tokenizer), causal=False)
        batch['input_ids'], batch['labels'] = self._masker.torch_mask_tokens(batch['input_ids'])
        return batch
