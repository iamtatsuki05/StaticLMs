"""Collators: `causal_lm_collator` for the blocks of `staticlms.data.tokenize_into_blocks`, and the packed collators.

Packing puts whole documents in rows of at most `block_size` tokens, kept apart in attention. Adapted from MIREI's
`packing.py` (https://github.com/iamtatsuki05/MIREI, MIT License).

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

import dataclasses
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import torch
from transformers import DataCollatorForLanguageModeling, PreTrainedTokenizerBase, default_data_collator

SEQ_LENGTHS = 'seq_lengths'
"""Column of the packed rows that holds the lengths of their documents."""


def causal_lm_collator(features: list[Any]) -> dict[str, Any]:
    """`transformers.default_data_collator`, with `labels` a copy of `input_ids`: the batch of `run_clm.py`'s blocks,
    whose `labels` column is a copy of `input_ids`. The causal language model shifts the labels itself.

    The blocks hold no labels, which would double the size of their cache.
    """
    batch = default_data_collator(features)
    batch['labels'] = batch['input_ids'].clone()
    return batch


class BlockMaskedLMCollator(DataCollatorForLanguageModeling):
    """`DataCollatorForLanguageModeling` for the blocks of `staticlms.data.tokenize_into_blocks`, without the attention
    mask its padding adds when every row is as long as the longest: all ones, it changes no score.

    Under `torch.compile`, transformers cannot read a mask's values, so an all-ones mask becomes an attention mask in
    the graph, and SDPA then runs its memory-efficient kernel instead of its flash kernel. A batch with padding keeps
    its mask.
    """

    def __call__(self, features: list[Any], return_tensors: str | None = None) -> dict[str, Any]:
        batch: dict[str, Any] = super().__call__(features, return_tensors)
        mask = batch.get('attention_mask')
        if isinstance(mask, torch.Tensor) and bool(mask.all()):
            del batch['attention_mask']
        return batch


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
    """Collate packed causal LM rows (`input_ids` and `seq_lengths`) into right-padded batches with `document_ids`.

    Expands each row's `seq_lengths` into per-token `document_ids` (`-1` at padding) and sets `labels` to `input_ids`
    with `-100` at padding positions (and at document starts when `mask_document_starts=True`, preventing predictions
    across document boundaries).

    Requires a `static_lm` model: standard `transformers` models ignore `document_ids` and attend across packed
    documents.

    Args:
        tokenizer (`PreTrainedTokenizerBase`):
            Tokenizer used to create the packed rows; must define `pad_token_id`.
        mask_document_starts (`bool`, *optional*, defaults to `True`):
            Set `labels` to `-100` on the first token of every packed document.

    Raises:
        ValueError: If `tokenizer.pad_token_id` is `None`.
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
    """Collate packed masked LM rows (`input_ids` and `seq_lengths`) into right-padded batches with `document_ids`.

    Expands each row's `seq_lengths` into per-token `document_ids` (`-1` at padding) and, when `mlm=True`, applies
    `DataCollatorForLanguageModeling` token masking (leaving special tokens and padding unmasked).

    Requires a `static_lm` model: standard `transformers` models ignore `document_ids` and attend across packed
    documents.

    Args:
        tokenizer (`PreTrainedTokenizerBase`):
            Tokenizer used to create the packed rows; must define `pad_token_id` and `mask_token_id`.
        mlm_probability (`float`, *optional*, defaults to `0.15`):
            Fraction of non-special tokens selected for masking by `DataCollatorForLanguageModeling`.
        mlm (`bool`, *optional*, defaults to `True`):
            Apply token masking and build `labels` inside `__call__`. `StaticLMTrainer` sets `mlm=False` on the
            training dataloader so masking runs deterministically per step on device.

    Raises:
        ValueError: If `tokenizer.pad_token_id` is `None`.
    """

    tokenizer: PreTrainedTokenizerBase
    mlm_probability: float = 0.15
    mlm: bool = True
    masker: DataCollatorForLanguageModeling = field(init=False)

    def __post_init__(self) -> None:
        self._pad_token_id = _pad_token_id(self.tokenizer)
        self.masker = DataCollatorForLanguageModeling(self.tokenizer, mlm=True, mlm_probability=self.mlm_probability)

    def __call__(self, examples: Sequence[Mapping[str, Any]]) -> dict[str, torch.Tensor]:
        batch = _packed_batch(examples, self._pad_token_id)
        if self.mlm:
            batch['input_ids'], batch['labels'] = self.masker.torch_mask_tokens(batch['input_ids'])
        return batch


def unmasked_collator(
    collator: Callable[..., Any],
) -> tuple[Callable[..., Any], DataCollatorForLanguageModeling] | None:
    """For StaticLMs' collators of a masked language model (`BlockMaskedLMCollator`, `PackedMaskedLMCollator`), the
    same collator without masking and the `DataCollatorForLanguageModeling` whose rates `mask_tokens` draws with; None
    for any other collator, which keeps masking as it does.

    `StaticLMTrainer` masks training batches itself, from a generator seeded by the step, so that a resumed run draws
    the masks of an unbroken one: a collator draws them ahead of the step, from generators that a checkpoint does
    not hold (the global ones, or those of data-loader workers).
    """
    if type(collator) is PackedMaskedLMCollator and collator.mlm:
        return dataclasses.replace(collator, mlm=False), collator.masker
    if type(collator) is BlockMaskedLMCollator and collator.mlm:
        if collator.whole_word_mask or collator.return_tensors != 'pt':
            raise ValueError("StaticLMTrainer masks token by token in torch: no whole_word_mask, return_tensors 'pt'")
        return dataclasses.replace(collator, mlm=False), collator
    return None


def mask_tokens(
    batch: dict[str, Any], masker: DataCollatorForLanguageModeling, generator: torch.Generator
) -> dict[str, Any]:
    """`batch` with `input_ids` masked and `labels` set as `masker.torch_mask_tokens` does, on the device of the
    batch and drawn from `generator`: of the tokens that are not special, a share `mlm_probability` is chosen, of
    those a share `mask_replace_prob` becomes the mask token and a share `random_replace_prob` a random token, and the
    rest is left; `labels` are the chosen tokens, -100 elsewhere.

    The special tokens are the tokenizer's (`all_special_ids`, padding among them), which `torch_mask_tokens` finds
    through the tokenizer when the batch has no `special_tokens_mask`.
    """
    batch = dict(batch)
    input_ids: torch.Tensor = batch['input_ids']
    tokenizer = masker.tokenizer
    special = torch.isin(input_ids, torch.tensor(tokenizer.all_special_ids, device=input_ids.device))

    def drawn(probability: float) -> torch.Tensor:
        return torch.rand(input_ids.shape, generator=generator, device=input_ids.device) < probability

    assert masker.mlm_probability is not None  # a float once mlm is true
    chosen = drawn(masker.mlm_probability) & ~special
    labels = input_ids.masked_fill(~chosen, -100)
    replaced = drawn(masker.mask_replace_prob) & chosen
    masked = input_ids.masked_fill(replaced, tokenizer.mask_token_id)
    if masker.mask_replace_prob < 1 and masker.random_replace_prob > 0:
        randomised = drawn(masker.random_replace_prob / (1 - masker.mask_replace_prob)) & chosen & ~replaced
        words = torch.randint(len(tokenizer), input_ids.shape, generator=generator, device=input_ids.device)
        masked = torch.where(randomised, words, masked)
    batch['input_ids'], batch['labels'] = masked, labels
    return batch
