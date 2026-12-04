"""Packing: whole documents in rows of at most `block_size` tokens, and collators that keep the documents apart."""

import importlib.metadata
import logging
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from datasets import Dataset
from transformers import (
    BertTokenizer,
    DataCollatorForLanguageModeling,
    DynamicCache,
    PreTrainedModel,
    default_data_collator,
)

from staticlm import StaticLMConfig, StaticLMForCausalLM, StaticLMForMaskedLM
from staticlm.cli.arguments import DataTrainingArguments
from staticlm.data import DataArguments, load_raw_dataset, tokenize_into_blocks
from staticlm.data_collator import (
    BlockMaskedLMCollator,
    PackedCausalLMCollator,
    PackedMaskedLMCollator,
    causal_lm_collator,
    mask_tokens,
    unmasked_collator,
)
from staticlm.models.static_lm.configuration_static_lm import DEFAULT_TEXT_CONFIG
from tests.text_data import FIRST_WORD_ID, SPECIAL_TOKENS, save_tokenizer, write_text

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
    rows = tokenize_into_blocks(load_raw_dataset(args, 'validation'), tokenizer, block_size, args)
    assert isinstance(rows, Dataset)
    return rows


def _segments(row: dict[str, Any]) -> list[list[int]]:
    ids, segments, start = row['input_ids'], [], 0
    for length in row['seq_lengths']:
        segments.append(ids[start : start + length])
        start += length
    assert start == len(ids)
    return segments


def test_the_causal_batch_of_blocks_is_that_of_blocks_with_a_labels_column(
    tmp_path: Path, tokenizer: BertTokenizer
) -> None:
    _documents(tmp_path / 'valid.txt')
    blocks = list(_rows(DataArguments(validation_file=str(tmp_path / 'valid.txt')), tokenizer, 8))[:4]

    batch = causal_lm_collator(blocks)

    expected = default_data_collator([{**block, 'labels': block['input_ids']} for block in blocks])
    assert batch.keys() == expected.keys() == {'input_ids', 'labels'}
    assert all(torch.equal(batch[key], expected[key]) and batch[key].dtype == expected[key].dtype for key in batch)
    assert batch['labels'].data_ptr() != batch['input_ids'].data_ptr()


def test_the_masked_batch_of_blocks_is_the_transformers_batch_without_its_all_ones_mask(
    tmp_path: Path, tokenizer: BertTokenizer
) -> None:
    _documents(tmp_path / 'valid.txt')
    blocks = list(_rows(DataArguments(validation_file=str(tmp_path / 'valid.txt')), tokenizer, 8))[:4]

    torch.manual_seed(0)
    batch = BlockMaskedLMCollator(tokenizer, mlm=True)(blocks)
    torch.manual_seed(0)
    expected = DataCollatorForLanguageModeling(tokenizer, mlm=True)(blocks)

    assert expected['attention_mask'].all()
    assert batch.keys() == expected.keys() - {'attention_mask'}
    assert all(torch.equal(batch[key], expected[key]) for key in batch)
    padded = BlockMaskedLMCollator(tokenizer, mlm=True)([{'input_ids': A}, {'input_ids': B}])
    assert not padded['attention_mask'].all()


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
        rows = tokenize_into_blocks(load_raw_dataset(args, 'validation'), tokenizer, 8, args)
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


def _no_trl(name: str) -> str:
    raise importlib.metadata.PackageNotFoundError(name)


@pytest.mark.parametrize(
    ('installed', 'message'), [(_no_trl, 'distribution was not found'), (lambda name: '1.18.2', 'found trl==1.18.2')]
)
def test_packing_needs_a_recent_trl(monkeypatch: pytest.MonkeyPatch, installed: Any, message: str) -> None:
    monkeypatch.setattr(importlib.metadata, 'version', installed)
    with pytest.raises(
        ImportError, match=r"^packing needs trl>=1\.19\.0: pip install 'staticlm\[packing\]'$"
    ) as raised:
        DataArguments(validation_file='valid.txt', packing=True)
    # What was found stays in the chained error.
    assert message in str(raised.value.__cause__)


ROWS = [
    {'input_ids': [CLS, 5, 6, SEP, CLS, 7, SEP], 'seq_lengths': [4, 3]},
    {'input_ids': [CLS, 8, 9, 10, SEP], 'seq_lengths': [5]},
]


def test_causal_lm_collator_numbers_the_documents_and_skips_document_starts_and_padding(
    tokenizer: BertTokenizer,
) -> None:
    batch = PackedCausalLMCollator(tokenizer)(ROWS)

    assert set(batch) == {'input_ids', 'document_ids', 'labels'}
    assert batch['input_ids'].tolist() == [[CLS, 5, 6, SEP, CLS, 7, SEP], [CLS, 8, 9, 10, SEP, PAD, PAD]]
    assert batch['document_ids'].tolist() == [[0, 0, 0, 0, 1, 1, 1], [0, 0, 0, 0, 0, -1, -1]]
    assert batch['labels'].tolist() == [[-100, 5, 6, SEP, -100, 7, SEP], [-100, 8, 9, 10, SEP, -100, -100]]

    kept = PackedCausalLMCollator(tokenizer, mask_document_starts=False)(ROWS)['labels']
    assert kept.tolist()[0] == [CLS, 5, 6, SEP, CLS, 7, SEP]


def test_masked_lm_collator_never_masks_special_tokens_or_padding(tokenizer: BertTokenizer) -> None:
    # At probability 1 every token the collator may choose is chosen.
    batch = PackedMaskedLMCollator(tokenizer, mlm_probability=1.0)(ROWS)

    assert set(batch) == {'input_ids', 'document_ids', 'labels'}
    original = torch.tensor([ROWS[0]['input_ids'], ROWS[1]['input_ids'] + [PAD, PAD]])
    special = torch.isin(original, torch.arange(len(SPECIAL_TOKENS)))
    assert torch.equal(batch['labels'][special], torch.full_like(original[special], -100))
    assert torch.equal(batch['input_ids'][special], original[special])
    assert torch.equal(batch['labels'][~special], original[~special])
    assert batch['document_ids'].tolist() == [[0, 0, 0, 0, 1, 1, 1], [0, 0, 0, 0, 0, -1, -1]]


def test_mask_tokens_draws_the_shares_of_the_transformers_collator(tokenizer: BertTokenizer) -> None:
    masker = DataCollatorForLanguageModeling(tokenizer, mlm=True, mlm_probability=0.3)
    words = torch.randint(FIRST_WORD_ID, V, (200, 100), generator=torch.Generator().manual_seed(0))
    words[:, 0], words[:, -1], words[:, 50] = CLS, SEP, PAD

    batch = mask_tokens({'input_ids': words}, masker, torch.Generator().manual_seed(1))

    chosen = batch['labels'] != -100
    assert not chosen[:, [0, 50, -1]].any()
    assert torch.equal(batch['labels'][chosen], words[chosen])
    assert torch.equal(batch['input_ids'][~chosen], words[~chosen])
    share = chosen.float().mean() / (97 / 100)
    masked = (batch['input_ids'][chosen] == MASK).float().mean()
    changed = (batch['input_ids'][chosen] != words[chosen]).float().mean()
    # 19,400 words, 5,820 chosen: three standard errors at most. A random word is one of the 20 tokens: [MASK] in
    # 1 of 20 (counted as masked), the word itself in 1 of 20 (unchanged).
    assert abs(share - 0.3) < 0.01 and abs(masked - 0.805) < 0.017 and abs(changed - masked - 0.09) < 0.012
    again = mask_tokens({'input_ids': words}, masker, torch.Generator().manual_seed(1))
    assert torch.equal(again['input_ids'], batch['input_ids'])


def test_the_unmasked_collator_of_a_masked_lm_collator_masks_nothing(tokenizer: BertTokenizer) -> None:
    for collator, rows in (
        (PackedMaskedLMCollator(tokenizer, mlm_probability=1.0), ROWS),
        (BlockMaskedLMCollator(tokenizer, mlm=True, mlm_probability=1.0), [{'input_ids': ROWS[0]['input_ids']}]),
    ):
        found = unmasked_collator(collator)
        assert found is not None
        unmasked, masker = found
        assert masker.mlm_probability == 1.0
        assert unmasked(rows)['input_ids'].tolist()[0] == ROWS[0]['input_ids']
    assert unmasked_collator(PackedCausalLMCollator(tokenizer)) is None
    assert unmasked_collator(causal_lm_collator) is None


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
BODIES = {'gpt2': (StaticLMForCausalLM, GPT2), 'bert': (StaticLMForMaskedLM, BERT)}

A = [CLS, 5, 6, 7, SEP]
B = [CLS, 8, 9, 10, 11, 12, SEP]
OTHER_A = [CLS, 13, 14, 15, SEP]


def _model(body: str, attn_implementation: str, text_config: dict[str, Any] | None = None) -> PreTrainedModel:
    torch.manual_seed(0)
    model_class, default_text_config = BODIES[body]
    config = StaticLMConfig(vocab_size=V, embedding_size=8, text_config=text_config or default_text_config)
    config._attn_implementation = attn_implementation
    config.get_text_config()._attn_implementation = attn_implementation
    model: PreTrainedModel = model_class(config, torch.randn(V, 8)).eval()
    return model


def _collate(body: str, tokenizer: BertTokenizer, rows: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
    # mlm_probability=0 leaves every token as it is, so that the two runs below read the same input.
    if body == 'gpt2':
        return PackedCausalLMCollator(tokenizer)(rows)
    return PackedMaskedLMCollator(tokenizer, mlm_probability=0.0)(rows)


def _logits(model: torch.nn.Module, batch: dict[str, torch.Tensor]) -> torch.Tensor:
    with torch.no_grad():
        return model(batch['input_ids'], document_ids=batch['document_ids']).logits.float()


PRECISIONS = ['float32', 'bfloat16_weights', 'bfloat16_autocast']


@pytest.mark.parametrize('precision', PRECISIONS)
@pytest.mark.parametrize('attn_implementation', ['sdpa', 'eager'])
@pytest.mark.parametrize('body', sorted(BODIES))
def test_a_packed_document_is_scored_as_if_it_were_alone(
    tokenizer: BertTokenizer, body: str, attn_implementation: str, precision: str
) -> None:
    model = _model(body, attn_implementation)
    if precision == 'bfloat16_weights':
        model = model.bfloat16()
    # A short second row pads the first: padding must not reach the documents either.
    short = {'input_ids': [CLS, 5, SEP], 'seq_lengths': [3]}
    with torch.autocast('cpu', dtype=torch.bfloat16, enabled=precision == 'bfloat16_autocast'):
        packed = _logits(model, _collate(body, tokenizer, [{'input_ids': A + B, 'seq_lengths': [5, 7]}, short]))
        changed = _logits(model, _collate(body, tokenizer, [{'input_ids': OTHER_A + B, 'seq_lengths': [5, 7]}, short]))
        alone = _logits(model, _collate(body, tokenizer, [{'input_ids': B, 'seq_lengths': [7]}]))
        short_alone = _logits(model, _collate(body, tokenizer, [short]))

    assert torch.isfinite(packed).all()
    # The other document of the row has no effect at all; alone, the document runs at another sequence length,
    # which bfloat16 rounds differently.
    torch.testing.assert_close(changed[0, 5:12], packed[0, 5:12], rtol=0, atol=1e-5)
    tolerance = 1e-5 if precision == 'float32' else 5e-2
    torch.testing.assert_close(packed[0, 5:12], alone[0], rtol=0, atol=tolerance)
    torch.testing.assert_close(packed[1, :3], short_alone[0], rtol=0, atol=tolerance)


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


def test_the_transformer_gets_the_mask_and_never_the_document_ids(tokenizer: BertTokenizer) -> None:
    # GPT-2 and BERT take any keyword and drop the ones they do not know, so document_ids must stop at
    # StaticLMModel, which turns them into the mask and the positions.
    model = _model('gpt2', 'sdpa')
    seen: dict[str, Any] = {}
    text_forward = model.model.text_model.forward

    def spy(*args: Any, **kwargs: Any) -> Any:
        seen.update(kwargs)
        return text_forward(*args, **kwargs)

    model.model.text_model.forward = spy
    _logits(model, _collate('gpt2', tokenizer, [{'input_ids': A + B, 'seq_lengths': [5, 7]}]))

    assert 'document_ids' not in seen
    assert seen['attention_mask'].shape == (1, 1, 12, 12)
    assert seen['position_ids'].tolist() == [[0, 1, 2, 3, 4, 0, 1, 2, 3, 4, 5, 6]]


def test_document_ids_replace_the_attention_mask_and_the_positions(tokenizer: BertTokenizer) -> None:
    model = _model('gpt2', 'sdpa')
    batch = _collate('gpt2', tokenizer, [{'input_ids': A, 'seq_lengths': [5]}])
    for name in ('attention_mask', 'position_ids'):
        with pytest.raises(ValueError, match=f'document_ids make the attention mask and the positions; got {name}'):
            model(
                batch['input_ids'], document_ids=batch['document_ids'], **{name: torch.ones_like(batch['input_ids'])}
            )


def test_generation_and_the_cache_refuse_document_ids(tokenizer: BertTokenizer) -> None:
    model = _model('gpt2', 'sdpa')
    assert isinstance(model, StaticLMForCausalLM)
    batch = _collate('gpt2', tokenizer, [{'input_ids': A, 'seq_lengths': [5]}])
    with pytest.raises(ValueError, match=r"model_kwargs` are not used by the model: \['document_ids'\]"):
        model.generate(batch['input_ids'], document_ids=batch['document_ids'], max_new_tokens=2)
    with pytest.raises(ValueError, match='document_ids are for packed training and scoring, not with a cache'):
        model(batch['input_ids'], document_ids=batch['document_ids'], cache=DynamicCache())


def test_packing_refuses_a_transformer_with_local_attention(tokenizer: BertTokenizer) -> None:
    # ModernBERT attends within a window of local_attention tokens in two of every three layers; a full 4D mask
    # would widen that window to the whole document.
    modernbert = {
        'model_type': 'modernbert',
        'hidden_size': H,
        'num_hidden_layers': 3,
        'num_attention_heads': 2,
        'intermediate_size': 2 * H,
        'max_position_embeddings': 16,
        'local_attention': 4,
        'vocab_size': 1,
        'pad_token_id': 0,
        'bos_token_id': None,
        'eos_token_id': None,
        'cls_token_id': None,
        'sep_token_id': None,
    }
    model = _model('bert', 'sdpa', modernbert)
    batch = _collate('bert', tokenizer, [{'input_ids': A + B, 'seq_lengths': [5, 7]}])
    with pytest.raises(
        ValueError,
        match="packing needs full attention in every layer, but modernbert has layers of 'sliding_attention'",
    ):
        model(batch['input_ids'], document_ids=batch['document_ids'])
    with pytest.raises(ValueError, match='packing needs full attention'):
        model.model.check_packing()


LLAMA = {
    'model_type': 'llama',
    'hidden_size': H,
    'num_hidden_layers': 2,
    'num_attention_heads': 2,
    'num_key_value_heads': 2,
    'intermediate_size': 2 * H,
    'max_position_embeddings': 16,
    'vocab_size': 1,
    'pad_token_id': None,
    'bos_token_id': None,
    'eos_token_id': None,
}


@pytest.mark.parametrize('is_causal', [True, False])
def test_packing_attends_in_the_direction_the_transformer_does(is_causal: bool) -> None:
    # transformers makes a bidirectional mask for a config with is_causal: false although Llama's attention modules
    # still declare is_causal = True; a packed text must be read the same way.
    model = _model('bert', 'sdpa', LLAMA | {'is_causal': is_causal})
    ids = torch.randint(5, V, (1, 10), generator=torch.Generator().manual_seed(0))
    other_last = ids.clone()
    other_last[0, -1] = 5 if ids[0, -1] != 5 else 6

    def first_sees_last(**kwargs: torch.Tensor) -> bool:
        with torch.no_grad():
            return not torch.equal(model(ids, **kwargs).logits[0, 0], model(other_last, **kwargs).logits[0, 0])

    assert first_sees_last() is not is_causal
    assert first_sees_last(document_ids=torch.zeros_like(ids)) is not is_causal


def test_a_document_id_that_comes_back_starts_a_new_document() -> None:
    # Positions restart where the id changes, so the mask must part the documents there too.
    model = _model('gpt2', 'sdpa')
    ids = torch.randint(5, V, (1, 6), generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        repeated = model(ids, document_ids=torch.tensor([[0, 0, 1, 1, 0, 0]])).logits
        distinct = model(ids, document_ids=torch.tensor([[0, 0, 1, 1, 2, 2]])).logits
    torch.testing.assert_close(repeated, distinct, rtol=0, atol=0)


@pytest.mark.parametrize('collator', [PackedCausalLMCollator, PackedMaskedLMCollator])
def test_collators_need_a_pad_token_when_they_are_made(tokenizer: BertTokenizer, collator: Any) -> None:
    tokenizer.pad_token = None
    with pytest.raises(
        ValueError, match='packing pads rows with the pad token, which the tokenizer BertTokenizer lacks'
    ):
        collator(tokenizer)
