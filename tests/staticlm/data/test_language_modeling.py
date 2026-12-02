import subprocess
import sys
from itertools import chain, pairwise
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from datasets import Dataset, List, Value
from transformers import BertTokenizer

from staticlm.data.language_modeling import (
    DataArguments,
    first_blocks,
    group_texts,
    load_raw_dataset,
    resolve_block_size,
    tokenize_into_blocks,
)
from staticlm.train.arguments import DataTrainingArguments
from tests.staticlm.slow_parquet import REPO_ROOT, write_parquet
from tests.staticlm.text_data import FIRST_WORD_ID, save_tokenizer, write_text

V = 20


@pytest.fixture
def tokenizer(tmp_path: Path) -> BertTokenizer:
    return save_tokenizer(tmp_path / 'tokenizer', V)


def _blocks(
    args: DataArguments, tokenizer: BertTokenizer, block_size: int, labels: bool = True
) -> list[dict[str, Any]]:
    return list(tokenize_into_blocks(load_raw_dataset(args, 'validation'), tokenizer, block_size, args, labels))


def test_group_texts_concatenates_a_batch_and_drops_its_remainder() -> None:
    examples = {'input_ids': [[1, 2, 3], [4, 5], [6, 7, 8, 9]]}
    assert group_texts(examples, 4, labels=True) == {
        'input_ids': [[1, 2, 3, 4], [5, 6, 7, 8]],
        'labels': [[1, 2, 3, 4], [5, 6, 7, 8]],
    }
    assert group_texts(examples, 10, labels=False) == {'input_ids': []}


def test_blocks_are_the_tokens_of_the_non_empty_lines_in_order(tmp_path: Path, tokenizer: BertTokenizer) -> None:
    lines = ['w0 w1 w2', '', '   ', 'w3 w4', 'w5 w6 w7 w8 w9']
    (tmp_path / 'valid.txt').write_text('\n'.join(lines) + '\n')
    tokens = list(chain(*tokenizer([line for line in lines if line.strip()])['input_ids']))
    assert tokens[:6] == [2, FIRST_WORD_ID, FIRST_WORD_ID + 1, FIRST_WORD_ID + 2, 3, 2]  # [CLS] ... [SEP] [CLS]

    blocks = _blocks(DataArguments(validation_file=str(tmp_path / 'valid.txt')), tokenizer, 4)

    assert [block['input_ids'] for block in blocks] == [tokens[i : i + 4] for i in range(0, len(tokens) - 3, 4)]
    assert all(block['labels'] == block['input_ids'] for block in blocks)


def test_add_special_tokens_false_keeps_the_text_tokens_only(tmp_path: Path, tokenizer: BertTokenizer) -> None:
    write_text(tmp_path / 'valid.txt', [[5, 6, 7], [8, 9, 10, 11, 12]])
    args = DataArguments(validation_file=str(tmp_path / 'valid.txt'), add_special_tokens=False)
    assert [block['input_ids'] for block in _blocks(args, tokenizer, 4, labels=False)] == [
        [5, 6, 7, 8],
        [9, 10, 11, 12],
    ]


def test_blocks_declare_their_length(tmp_path: Path, tokenizer: BertTokenizer) -> None:
    write_text(tmp_path / 'valid.txt', [[5, 6, 7]] * 10)
    args = DataArguments(validation_file=str(tmp_path / 'valid.txt'))
    blocks = tokenize_into_blocks(load_raw_dataset(args, 'validation'), tokenizer, 8, args, labels=True)
    assert blocks.features == {'input_ids': List(Value('int32'), length=8), 'labels': List(Value('int32'), length=8)}


def test_each_batch_of_1000_texts_drops_its_own_remainder(tmp_path: Path, tokenizer: BertTokenizer) -> None:
    # 1,500 texts of 3 tokens: the first 1,000 give 3,000 tokens (428 blocks of 7, 4 left over), the other 500 give
    # 1,500 (214 blocks, 2 left over). One concatenation would give the same 642 blocks, shifted after the first 428.
    write_text(tmp_path / 'valid.txt', [[FIRST_WORD_ID]] * 1500)
    tokens = list(chain(*tokenizer(['w0'] * 1500)['input_ids']))
    kept = tokens[: 428 * 7] + tokens[3000 : 3000 + 214 * 7]

    blocks = _blocks(DataArguments(validation_file=str(tmp_path / 'valid.txt')), tokenizer, 7, labels=False)

    assert [block['input_ids'] for block in blocks] == [kept[i : i + 7] for i in range(0, len(kept), 7)]


def test_streaming_gives_the_same_blocks(tmp_path: Path, tokenizer: BertTokenizer) -> None:
    write_text(tmp_path / 'valid.txt', [[5 + i % 15] * (1 + i % 7) for i in range(2500)])
    args = DataArguments(validation_file=str(tmp_path / 'valid.txt'))
    expected = _blocks(args, tokenizer, 16)
    args.streaming = True
    assert _blocks(args, tokenizer, 16) == expected


def test_a_streamed_parquet_file_gives_the_same_blocks(tmp_path: Path, tokenizer: BertTokenizer) -> None:
    lines = np.random.default_rng(0).integers(FIRST_WORD_ID, V, (2501, 10))
    texts = [' '.join(f'w{i - FIRST_WORD_ID}' for i in line) for line in lines]
    path = tmp_path / 'valid.parquet'
    with pq.ParquetWriter(path, pa.schema({'text': pa.string()})) as writer:
        # Row groups of unequal sizes, which datasets reads in batches of the first one's.
        for start, stop in pairwise([0, 300, 1300, 1307, 1971, 2501]):
            writer.write_table(pa.table({'text': texts[start:stop]}))
    args = DataArguments(validation_file=str(path))
    expected = _blocks(args, tokenizer, 16, labels=False)
    args.streaming = True
    assert _blocks(args, tokenizer, 16, labels=False) == expected


def test_a_process_exits_cleanly_after_reading_part_of_a_parquet_stream(tmp_path: Path) -> None:
    save_tokenizer(tmp_path / 'tokenizer', V)
    path = write_parquet(tmp_path / 'valid.parquet', V)
    # 1,800 blocks are the first 3,000 texts, in the first range pyarrow reads; it reads the next one meanwhile.
    code = f"""
import tests.staticlm.slow_parquet
from transformers import AutoTokenizer
from staticlm.data.language_modeling import DataArguments, first_blocks, load_raw_dataset, tokenize_into_blocks
args = DataArguments(validation_file='slow://{path}', streaming=True)
tokenizer = AutoTokenizer.from_pretrained({str(tmp_path / 'tokenizer')!r})
blocks = tokenize_into_blocks(load_raw_dataset(args, 'validation'), tokenizer, 16, args, labels=False)
print(sum(1 for _ in first_blocks(blocks, 1800)))
"""
    # A separate process: the abort this guards against happens when the interpreter exits.
    run = subprocess.run(
        [sys.executable, '-c', code], check=False, capture_output=True, text=True, timeout=60, cwd=REPO_ROOT
    )

    assert (run.returncode, run.stdout) == (0, '1800\n'), run.stderr[-2000:]


def _write_parquet(path: Path, texts: list[str]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table({'id': list(range(len(texts))), 'text': texts}), path)
    return str(path)


def test_without_a_validation_split_the_train_split_is_divided(tmp_path: Path) -> None:
    texts = [f'text {i}' for i in range(200)]
    args = DataArguments(dataset_name=str(tmp_path / 'data'), validation_split_percentage=10)
    _write_parquet(tmp_path / 'data' / 'train.parquet', texts)

    assert [row['text'] for row in load_raw_dataset(args, 'validation')] == texts[:20]
    assert [row['text'] for row in load_raw_dataset(args, 'train')] == texts[20:]


@pytest.mark.parametrize('source', ['dataset_name', 'train_file'])
def test_streaming_needs_a_validation_split(tmp_path: Path, source: str) -> None:
    # run_clm.py would hold out rows by their index in the stream, which every dataloader worker counts anew.
    path = _write_parquet(tmp_path / 'data' / 'train.parquet', ['a', 'b'])
    if source == 'dataset_name':
        args = DataTrainingArguments(dataset_name=str(tmp_path / 'data'), streaming=True)
    else:
        args = DataTrainingArguments(train_file=path, streaming=True)
    for split in ('train', 'validation'):
        with pytest.raises(ValueError, match='streaming needs data with a validation split'):
            load_raw_dataset(args, split)


def test_the_cache_is_reused_when_only_other_arguments_change(tmp_path: Path, tokenizer: BertTokenizer) -> None:
    write_text(tmp_path / 'valid.txt', [[5, 6, 7]] * 10)

    def cache_files(**fields: Any) -> list[str]:
        args = DataArguments(validation_file=str(tmp_path / 'valid.txt'), **fields)
        blocks = tokenize_into_blocks(load_raw_dataset(args, 'validation'), tokenizer, 4, args, labels=True)
        return [entry['filename'] for entry in blocks.cache_files]

    first = cache_files()
    assert cache_files(max_eval_samples=3, validation_split_percentage=7, block_size=8) == first
    assert cache_files(add_special_tokens=False) != first


def test_a_dataset_directory_with_a_validation_split_keeps_it(tmp_path: Path) -> None:
    _write_parquet(tmp_path / 'data' / 'train.parquet', ['a', 'b'])
    _write_parquet(tmp_path / 'data' / 'validation.parquet', ['c'])
    args = DataArguments(dataset_name=str(tmp_path / 'data'))
    assert [row['text'] for row in load_raw_dataset(args, 'validation')] == ['c']


def test_the_text_column_or_else_the_first_column_is_read(tmp_path: Path, tokenizer: BertTokenizer) -> None:
    path = tmp_path / 'valid.parquet'
    pq.write_table(pa.table({'body': ['w0 w1 w2'], 'other': ['w9']}), path)
    blocks = _blocks(DataArguments(validation_file=str(path)), tokenizer, 5, labels=False)
    assert blocks == [{'input_ids': [2, 5, 6, 7, 3]}]


@pytest.mark.parametrize(
    ('fields', 'message'),
    [
        ({'dataset_name': 'd', 'validation_file': 'v.txt'}, 'set dataset_name or data files, not both'),
        ({'validation_file': 'valid.bin'}, r"valid\.bin must end in one of \['csv', 'json', 'parquet', 'txt'\]"),
        ({'validation_split_percentage': 0}, 'validation_split_percentage must be in 1..99'),
        ({'validation_split_percentage': 100}, 'validation_split_percentage must be in 1..99'),
        ({'block_size': 0}, 'block_size must be positive'),
        ({'max_eval_samples': 0}, 'max_eval_samples must be positive'),
        ({'streaming': True, 'preprocessing_num_workers': 2}, 'streaming tokenizes while iterating'),
        ({'streaming': True, 'overwrite_cache': True}, 'streaming tokenizes while iterating'),
    ],
)
def test_bad_data_arguments_are_rejected(fields: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        DataArguments(**fields)


def test_block_size_defaults_to_and_is_limited_by_the_model() -> None:
    assert resolve_block_size(None, 512) == 512
    assert resolve_block_size(32, 512) == 32
    with pytest.raises(ValueError, match='block_size 1024 exceeds the max_position_embeddings of the model'):
        resolve_block_size(1024, 512)


def test_block_size_must_hold_whole_spans() -> None:
    assert resolve_block_size(8, 16, span_length=4) == 8
    with pytest.raises(ValueError, match=r'block_size 6 must be a multiple of the span_length of the model \(4\)'):
        resolve_block_size(6, 16, span_length=4)


def test_first_blocks_takes_at_most_what_there_is() -> None:
    blocks = Dataset.from_dict({'input_ids': [[1], [2], [3]]})
    assert first_blocks(blocks, None) is blocks
    assert first_blocks(blocks, 2)['input_ids'] == [[1], [2]]
    assert len(first_blocks(blocks, 10)) == 3
    assert list(first_blocks(blocks.to_iterable_dataset(), 2)) == [{'input_ids': [1]}, {'input_ids': [2]}]
