"""Packing: whole documents in rows of at most `block_size` tokens, and collators that keep the documents apart."""

import logging
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from datasets import Dataset
from transformers import BertTokenizer

from staticlm import StaticLMConfig, StaticLMForCausalLM, StaticLMForMaskedLM
from staticlm.data.language_modeling import DataArguments, load_raw_dataset, tokenize_into_blocks
from staticlm.data.packing import PackedCausalLMCollator, PackedMaskedLMCollator, mean_row_length
from staticlm.models.static_lm.configuration_static_lm import DEFAULT_TEXT_CONFIG
from staticlm.train.arguments import DataTrainingArguments
from tests.staticlm.text_data import FIRST_WORD_ID, SPECIAL_TOKENS, save_tokenizer, write_text

V = 20
PAD, CLS, SEP, MASK = 0, 2, 3, 4


@pytest.fixture
def tokenizer(tmp_path: Path) -> BertTokenizer:
    return save_tokenizer(tmp_path / 'tokenizer', V)


def _documents(path: Path, count: int = 300, longest: int = 12) -> list[list[int]]:
    """`count` lines of 1 to `longest` random words, written to `path`; returns their word ids."""
    rng = np.random.default_rng(0)
    lines = [rng.integers(FIRST_WORD_ID, V, rng.integers(1, longest + 1)).tolist() for _ in range(count)]
    write_text(path, lines)
    return lines


def _rows(args: DataArguments, tokenizer: BertTokenizer, block_size: int) -> Dataset:
    rows = tokenize_into_blocks(load_raw_dataset(args, 'validation'), tokenizer, block_size, args, labels=False)
    assert isinstance(rows, Dataset)
    return rows


def _segments(row: dict[str, Any]) -> list[list[int]]:
    ids, segments, start = row['input_ids'], [], 0
    for length in row['seq_lengths']:
        segments.append(ids[start : start + length])
        start += length
    assert start == len(ids)
    return segments


def test_bfd_puts_each_document_whole_in_one_row(tmp_path: Path, tokenizer: BertTokenizer) -> None:
    lines = _documents(tmp_path / 'valid.txt')
    documents = [[CLS, *line, SEP] for line in lines]
    args = DataArguments(validation_file=str(tmp_path / 'valid.txt'), packing=True, packing_strategy='bfd')

    rows = list(_rows(args, tokenizer, 8))

    assert all(len(row['input_ids']) <= 8 for row in rows)
    # Each document is one segment of one row, cut after 8 tokens; nothing else is in the rows.
    assert Counter(map(tuple, (s for row in rows for s in _segments(row)))) == Counter(
        tuple(document[:8]) for document in documents
    )


def test_bfd_split_keeps_every_token(tmp_path: Path, tokenizer: BertTokenizer) -> None:
    lines = _documents(tmp_path / 'valid.txt')
    args = DataArguments(validation_file=str(tmp_path / 'valid.txt'), packing=True)

    rows = list(_rows(args, tokenizer, 8))

    assert all(len(row['input_ids']) <= 8 for row in rows)
    assert sum(len(row['input_ids']) for row in rows) == sum(len(line) + 2 for line in lines)
    # A document longer than a row continues in pieces of 8 and a last, shorter piece.
    pieces = Counter(map(tuple, (s for row in rows for s in _segments(row))))
    for line in lines:
        document = [CLS, *line, SEP]
        for start in range(0, len(document), 8):
            assert pieces[tuple(document[start : start + 8])] > 0


def test_packing_logs_the_tokens_cut_off(
    tmp_path: Path, tokenizer: BertTokenizer, caplog: pytest.LogCaptureFixture
) -> None:
    write_text(tmp_path / 'valid.txt', [[5] * 4, [6] * 10])  # 6 and 12 tokens with [CLS] and [SEP]
    args = DataArguments(validation_file=str(tmp_path / 'valid.txt'), packing=True, packing_strategy='bfd')

    with caplog.at_level(logging.INFO, logger='staticlm'):
        _rows(args, tokenizer, 8)

    assert 'packed 2 documents (18 tokens) into 2 rows of at most 8 tokens' in caplog.text
    assert 'cut 4 tokens (22.22%) off documents longer than a row' in caplog.text


def test_rows_are_cached_apart_from_blocks_and_by_strategy(tmp_path: Path, tokenizer: BertTokenizer) -> None:
    _documents(tmp_path / 'valid.txt')

    def cache_files(**fields: Any) -> list[str]:
        args = DataArguments(validation_file=str(tmp_path / 'valid.txt'), **fields)
        rows = tokenize_into_blocks(load_raw_dataset(args, 'validation'), tokenizer, 8, args, labels=False)
        return [entry['filename'] for entry in rows.cache_files]

    blocks = cache_files()
    split = cache_files(packing=True)
    bfd = cache_files(packing=True, packing_strategy='bfd')
    assert len({tuple(blocks), tuple(bfd), tuple(split)}) == 3
    assert cache_files(packing=True) == split
    # Read back from the cache, each still holds what it was made with.
    assert _rows(DataArguments(validation_file=str(tmp_path / 'valid.txt')), tokenizer, 8).column_names == [
        'input_ids'
    ]
    assert _rows(DataArguments(validation_file=str(tmp_path / 'valid.txt'), packing=True), tokenizer, 8)['seq_lengths']


def test_packed_rows_take_no_labels(tmp_path: Path, tokenizer: BertTokenizer) -> None:
    _documents(tmp_path / 'valid.txt')
    args = DataArguments(validation_file=str(tmp_path / 'valid.txt'), packing=True)
    with pytest.raises(ValueError, match='the packed collators make the labels'):
        tokenize_into_blocks(load_raw_dataset(args, 'validation'), tokenizer, 8, args, labels=True)


@pytest.mark.parametrize(
    ('fields', 'message'),
    [
        ({'packing': True, 'streaming': True}, 'packing needs the whole dataset'),
        ({'packing': True, 'packing_strategy': 'wrapped'}, r"packing_strategy must be one of \['bfd_split', 'bfd'\]"),
        ({'packing_strategy': 'bfd'}, 'packing_strategy applies only with packing=true'),
        ({'packing_mask_document_starts': False}, 'packing_mask_document_starts applies only with packing=true'),
    ],
)
def test_bad_packing_arguments_are_rejected(fields: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        DataArguments(validation_file='valid.txt', **fields)


def test_document_starts_are_a_causal_lm_setting() -> None:
    with pytest.raises(ValueError, match='packing_mask_document_starts applies only to a causal language model'):
        DataTrainingArguments(train_file='train.txt', packing=True, mlm=True, packing_mask_document_starts=False)


def test_packing_needs_trl(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr('staticlm.data.language_modeling.find_spec', lambda name: None)
    with pytest.raises(ImportError, match=r"packing needs trl: pip install 'staticlm\[packing\]'"):
        DataArguments(validation_file='valid.txt', packing=True)


def test_mean_row_length_counts_the_tokens_of_the_rows_taken() -> None:
    rows = Dataset.from_dict({'input_ids': [[1] * 8, [1] * 5, [1] * 2], 'seq_lengths': [[8], [3, 2], [2]]})
    assert mean_row_length(rows) == 5
    assert mean_row_length(rows.select([1, 2])) == 3.5


ROWS = [
    {'input_ids': [CLS, 5, 6, SEP, CLS, 7, SEP], 'seq_lengths': [4, 3]},
    {'input_ids': [CLS, 8, 9, 10, SEP], 'seq_lengths': [5]},
]


def test_causal_lm_collator_restarts_positions_and_skips_document_starts_and_padding(
    tokenizer: BertTokenizer,
) -> None:
    batch = PackedCausalLMCollator(tokenizer)(ROWS)

    assert batch['input_ids'].tolist() == [[CLS, 5, 6, SEP, CLS, 7, SEP], [CLS, 8, 9, 10, SEP, PAD, PAD]]
    assert batch['position_ids'].tolist() == [[0, 1, 2, 3, 0, 1, 2], [0, 1, 2, 3, 4, 0, 0]]
    assert batch['labels'].tolist() == [[-100, 5, 6, SEP, -100, 7, SEP], [-100, 8, 9, 10, SEP, -100, -100]]
    allowed = batch['attention_mask'] == 0
    assert batch['attention_mask'].shape == (2, 1, 7, 7) and batch['attention_mask'].dtype == torch.float32
    # Row 0: [CLS] 7 [SEP] of the second document sees itself and nothing before it.
    assert allowed[0, 0, 5].tolist() == [False, False, False, False, True, True, False]
    # Row 1: the last real token sees its whole document and not the padding after it.
    assert allowed[1, 0, 4].tolist() == [True] * 5 + [False] * 2

    kept = PackedCausalLMCollator(tokenizer, mask_document_starts=False)(ROWS)['labels']
    assert kept.tolist()[0] == [CLS, 5, 6, SEP, CLS, 7, SEP]


def test_masked_lm_collator_never_masks_special_tokens_or_padding(tokenizer: BertTokenizer) -> None:
    # At probability 1 every token the collator may choose is chosen.
    batch = PackedMaskedLMCollator(tokenizer, mlm_probability=1.0)(ROWS)

    original = torch.tensor([ROWS[0]['input_ids'], ROWS[1]['input_ids'] + [PAD, PAD]])
    special = torch.isin(original, torch.arange(len(SPECIAL_TOKENS)))
    assert torch.equal(batch['labels'][special], torch.full_like(original[special], -100))
    assert torch.equal(batch['input_ids'][special], original[special])
    assert torch.equal(batch['labels'][~special], original[~special])
    assert batch['position_ids'].tolist() == [[0, 1, 2, 3, 0, 1, 2], [0, 1, 2, 3, 4, 0, 0]]
    allowed = batch['attention_mask'] == 0
    # Both directions within a document, nothing across.
    assert allowed[0, 0, 1].tolist() == [True] * 4 + [False] * 3
    assert allowed[0, 0, 5].tolist() == [False] * 4 + [True] * 3


def test_collators_reject_lengths_that_do_not_add_up(tokenizer: BertTokenizer) -> None:
    with pytest.raises(ValueError, match=r'seq_lengths \[4, 2\] do not add up to the 7 tokens of the row'):
        PackedCausalLMCollator(tokenizer)([{'input_ids': ROWS[0]['input_ids'], 'seq_lengths': [4, 2]}])


H = 16
GPT2 = DEFAULT_TEXT_CONFIG | {'n_embd': H, 'n_layer': 2, 'n_head': 2, 'n_positions': 16}
BERT = {
    'model_type': 'bert',
    'hidden_size': H,
    'num_hidden_layers': 2,
    'num_attention_heads': 2,
    'intermediate_size': 4 * H,
    'max_position_embeddings': 16,
    'vocab_size': 1,
    'hidden_dropout_prob': 0.0,
    'attention_probs_dropout_prob': 0.0,
}
MODERNBERT = {
    'model_type': 'modernbert',
    'hidden_size': H,
    'num_hidden_layers': 2,
    'num_attention_heads': 2,
    'intermediate_size': 2 * H,
    'max_position_embeddings': 16,
    'vocab_size': 1,
    'pad_token_id': 0,
    'bos_token_id': None,
    'eos_token_id': None,
    'cls_token_id': None,
    'sep_token_id': None,
}
BODIES = {
    'gpt2': (StaticLMForCausalLM, GPT2),
    'bert': (StaticLMForMaskedLM, BERT),
    'modernbert': (StaticLMForMaskedLM, MODERNBERT),
}

A = [CLS, 5, 6, 7, SEP]
B = [CLS, 8, 9, 10, 11, 12, SEP]
OTHER_A = [CLS, 13, 14, 15, SEP]


def _model(body: str, attn_implementation: str) -> StaticLMForCausalLM | StaticLMForMaskedLM:
    torch.manual_seed(0)
    model_class, text_config = BODIES[body]
    config = StaticLMConfig(vocab_size=V, embedding_size=8, text_config=text_config)
    config._attn_implementation = attn_implementation
    config.get_text_config()._attn_implementation = attn_implementation
    return model_class(config, torch.randn(V, 8)).eval()


def _collate(body: str, tokenizer: BertTokenizer, rows: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
    # mlm_probability=0 leaves every token as it is, so that the two runs below read the same input.
    if body == 'gpt2':
        return PackedCausalLMCollator(tokenizer)(rows)
    return PackedMaskedLMCollator(tokenizer, mlm_probability=0.0)(rows)


def _logits(model: torch.nn.Module, batch: dict[str, torch.Tensor]) -> torch.Tensor:
    with torch.no_grad():
        return model(
            batch['input_ids'], attention_mask=batch['attention_mask'], position_ids=batch['position_ids']
        ).logits


@pytest.mark.parametrize('attn_implementation', ['sdpa', 'eager'])
@pytest.mark.parametrize('body', sorted(BODIES))
def test_a_packed_document_is_scored_as_if_it_were_alone(
    tokenizer: BertTokenizer, body: str, attn_implementation: str
) -> None:
    model = _model(body, attn_implementation)
    # A short second row pads the first: padding must not reach the documents either.
    short = {'input_ids': [CLS, 5, SEP], 'seq_lengths': [3]}
    packed = _logits(model, _collate(body, tokenizer, [{'input_ids': A + B, 'seq_lengths': [5, 7]}, short]))
    changed = _logits(model, _collate(body, tokenizer, [{'input_ids': OTHER_A + B, 'seq_lengths': [5, 7]}, short]))
    alone = _logits(model, _collate(body, tokenizer, [{'input_ids': B, 'seq_lengths': [7]}]))

    torch.testing.assert_close(changed[0, 5:12], packed[0, 5:12], rtol=0, atol=1e-5)
    torch.testing.assert_close(packed[0, 5:12], alone[0], rtol=0, atol=1e-5)
    torch.testing.assert_close(packed[1, :3], _logits(model, _collate(body, tokenizer, [short]))[0], rtol=0, atol=1e-5)


@pytest.mark.parametrize('attn_implementation', ['sdpa', 'eager'])
def test_the_packed_causal_lm_loss_weighs_each_document_by_its_tokens(
    tokenizer: BertTokenizer, attn_implementation: str
) -> None:
    model = _model('gpt2', attn_implementation)
    batch = PackedCausalLMCollator(tokenizer)(
        [{'input_ids': A + B, 'seq_lengths': [5, 7]}, {'input_ids': A, 'seq_lengths': [5]}]
    )
    with torch.no_grad():
        loss = model(**batch).loss

    # Each document alone, every token but its first scored: 4 + 6 + 4 tokens.
    summed = 0.0
    for document in (A, B, A):
        ids = torch.tensor([document])
        with torch.no_grad():
            logits = model(ids).logits
        summed += F.cross_entropy(logits[0, :-1], ids[0, 1:], reduction='sum').item()
    assert loss.item() == pytest.approx(summed / 14, rel=1e-5)
