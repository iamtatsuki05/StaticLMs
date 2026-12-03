import json
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from datasets import Dataset, List, Value, load_from_disk
from transformers import BertTokenizer

from staticlm.cli.arguments import DataTrainingArguments, TokenizeArguments
from staticlm.cli.tokenize import tokenize
from staticlm.data import (
    TOKEN_BLOCKS_INFO,
    DataArguments,
    TokenBlocksInfo,
    load_blocks,
    load_raw_dataset,
    read_token_blocks,
    save_token_blocks,
    token_id_type,
    tokenize_into_blocks,
)
from tests.text_data import FIRST_WORD_ID, save_tokenizer, write_text

V = 20
PROCESSES = pytest.param(
    2,
    marks=pytest.mark.skipif(
        sys.version_info >= (3, 15),
        reason='datasets pickles the map function with dill, which fails on Python 3.15 (code.co_lnotab), so '
        'preprocessing_num_workers does not run there, with or without token blocks',
    ),
)
"""Two processes for `preprocessing_num_workers`."""


@pytest.fixture
def tokenizer(tmp_path: Path) -> BertTokenizer:
    return save_tokenizer(tmp_path / 'tokenizer', V)


def _write_lines(path: Path, count: int, seed: int) -> Path:
    """`count` lines of 1 to 9 random words, so that every block differs and the batches of 1,000 texts drop
    remainders of different lengths."""
    rng = np.random.default_rng(seed)
    return write_text(path, [rng.integers(FIRST_WORD_ID, V, rng.integers(1, 10)).tolist() for _ in range(count)])


def _tokenize(tmp_path: Path, text: Path, name: str, **fields: Any) -> Path:
    output_dir = tmp_path / 'blocks' / name
    tokenize(
        TokenizeArguments(
            text_file=str(text),
            static_model_name_or_path=str(tmp_path / 'tokenizer'),
            output_dir=str(output_dir),
            cache_dir=str(tmp_path / 'cache' / name),
            **{'block_size': 8} | fields,
        )
    )
    return output_dir


def _text_blocks(text: Path, tokenizer: BertTokenizer, block_size: int = 8, **fields: Any) -> list[list[int]]:
    args = DataArguments(validation_file=str(text), **fields)
    return list(tokenize_into_blocks(load_raw_dataset(args, 'validation'), tokenizer, block_size, args)['input_ids'])


@pytest.mark.parametrize('fields', [{}, {'add_special_tokens': False}])
def test_the_blocks_read_back_are_those_the_text_gives(
    tmp_path: Path, tokenizer: BertTokenizer, fields: dict[str, Any]
) -> None:
    text = _write_lines(tmp_path / 'train.txt', 2500, seed=0)

    directory = _tokenize(tmp_path, text, 'train', **fields)
    blocks = read_token_blocks([str(directory)], tokenizer, 8, fields.get('add_special_tokens', True), count=None)

    expected = _text_blocks(text, tokenizer, **fields)
    assert len(expected) > 1000
    assert list(blocks['input_ids']) == expected
    assert all(type(token) is int for token in blocks[0]['input_ids'])
    assert load_from_disk(directory).features == {'input_ids': List(Value('uint8'), length=8)}


@pytest.mark.parametrize('processes', [PROCESSES])
def test_blocks_cut_by_several_processes_read_back_as_the_text_gives_them(
    tmp_path: Path, tokenizer: BertTokenizer, processes: int
) -> None:
    text = _write_lines(tmp_path / 'train.txt', 2500, seed=0)
    directory = _tokenize(tmp_path, text, 'train', preprocessing_num_workers=processes)
    blocks = read_token_blocks([str(directory)], tokenizer, 8, True, count=None)
    assert list(blocks['input_ids']) == _text_blocks(text, tokenizer, preprocessing_num_workers=processes)


@pytest.mark.parametrize('processes', [None, PROCESSES])
def test_tokenize_writes_the_result_alone_and_its_intermediates_to_cache_dir(
    tmp_path: Path, tokenizer: BertTokenizer, datasets_cache: Path, processes: int | None
) -> None:
    text = _write_lines(tmp_path / 'train.txt', 50, seed=0)

    directory = _tokenize(tmp_path, text, 'train', preprocessing_num_workers=processes)

    assert {path.suffix for path in directory.iterdir()} == {'.arrow', '.json'}
    assert {path.name for path in directory.glob('*.json')} == {TOKEN_BLOCKS_INFO, 'dataset_info.json', 'state.json'}
    assert any((tmp_path / 'cache' / 'train').rglob('cache-*.arrow'))
    assert not any(datasets_cache.rglob('*.arrow'))
    info = json.loads((directory / TOKEN_BLOCKS_INFO).read_text())
    assert (info['text_file'], info['vocab_size'], info['block_size'], info['blocks']) == (
        str(text),
        V,
        8,
        len(_text_blocks(text, tokenizer)),
    )
    assert (info['add_special_tokens'], info['preprocessing_num_workers']) == (True, processes)


def test_an_hf_file_is_downloaded_into_cache_dir_once(
    tmp_path: Path, tokenizer: BertTokenizer, monkeypatch: pytest.MonkeyPatch
) -> None:
    text = _write_lines(tmp_path / 'train.txt', 50, seed=0)
    downloads: list[str] = []

    def get_file(self: object, rpath: str, lpath: str, **kwargs: Any) -> None:
        downloads.append(rpath)
        shutil.copy(text, lpath)

    monkeypatch.setattr('huggingface_hub.HfFileSystem.get_file', get_file)
    monkeypatch.setattr('huggingface_hub.constants.HF_HUB_CACHE', str(tmp_path / 'hub_cache'))
    remote, cache = 'hf://datasets/org/corpus/train.txt', tmp_path / 'cache'
    for name in ('a', 'b'):
        tokenize(
            TokenizeArguments(
                text_file=remote,
                static_model_name_or_path=str(tmp_path / 'tokenizer'),
                output_dir=str(tmp_path / name),
                cache_dir=str(cache),
                block_size=8,
            )
        )

    assert downloads == [remote]
    assert (cache / 'hub' / 'datasets' / 'org' / 'corpus' / 'train.txt').read_text() == text.read_text()
    assert not list(cache.rglob('*.incomplete')) and not (tmp_path / 'hub_cache').exists()
    assert json.loads((tmp_path / 'b' / TOKEN_BLOCKS_INFO).read_text())['text_file'] == remote
    blocks = read_token_blocks([str(tmp_path / 'b')], tokenizer, 8, True, count=None)
    assert list(blocks['input_ids']) == _text_blocks(text, tokenizer)


def test_tokenize_refuses_a_directory_that_holds_something(tmp_path: Path, tokenizer: BertTokenizer) -> None:
    text = _write_lines(tmp_path / 'train.txt', 50, seed=0)
    directory = _tokenize(tmp_path, text, 'train')
    with pytest.raises(FileExistsError, match='is not empty'):
        _tokenize(tmp_path, text, 'train')
    assert read_token_blocks([str(directory)], tokenizer, 8, True, count=None)['input_ids'] == _text_blocks(
        text, tokenizer
    )


@pytest.mark.parametrize(
    ('vocab_size', 'width'), [(256, 'uint8'), (257, 'uint16'), (65536, 'uint16'), (65537, 'uint32')]
)
def test_ids_take_the_smallest_unsigned_type_that_holds_the_vocabulary(vocab_size: int, width: str) -> None:
    assert token_id_type(vocab_size) == width


def test_several_directories_are_read_in_the_order_given_and_cut_at_count(
    tmp_path: Path, tokenizer: BertTokenizer
) -> None:
    first, second = _write_lines(tmp_path / 'a.txt', 30, seed=1), _write_lines(tmp_path / 'b.txt', 30, seed=2)
    a, b = _tokenize(tmp_path, first, 'a'), _tokenize(tmp_path, second, 'b')
    blocks_a, blocks_b = _text_blocks(first, tokenizer), _text_blocks(second, tokenizer)

    def read(directories: list[Path], count: int | None) -> list[list[int]]:
        return list(read_token_blocks([str(d) for d in directories], tokenizer, 8, True, count)['input_ids'])

    assert read([a, b], None) == blocks_a + blocks_b
    assert read([b, a], None) == blocks_b + blocks_a
    assert read([a, b], len(blocks_a) + 2) == blocks_a + blocks_b[:2]
    assert read([a, b], 3) == blocks_a[:3]


def test_blocks_of_another_vocabulary_block_size_or_special_tokens_are_refused(
    tmp_path: Path, tokenizer: BertTokenizer
) -> None:
    directory = str(_tokenize(tmp_path, _write_lines(tmp_path / 'a.txt', 30, seed=1), 'a'))
    larger = save_tokenizer(tmp_path / 'larger', V + 1)
    # The same number of tokens, two of them swapped.
    vocab = list(tokenizer.get_vocab())
    vocab[5], vocab[6] = vocab[6], vocab[5]
    swapped = BertTokenizer(vocab={token: i for i, token in enumerate(vocab)})

    with pytest.raises(ValueError, match=r'made for another run: vocab_size 20 where the run has 21; vocab_sha256'):
        read_token_blocks([directory], larger, 8, True, None)
    with pytest.raises(ValueError, match=r"made for another run: vocab_sha256 '[0-9a-f]{64}' where the run has"):
        read_token_blocks([directory], swapped, 8, True, None)
    with pytest.raises(ValueError, match='made for another run: block_size 8 where the run has 16$'):
        read_token_blocks([directory], tokenizer, 16, True, None)
    with pytest.raises(ValueError, match='made for another run: add_special_tokens True where the run has False$'):
        read_token_blocks([directory], tokenizer, 8, False, None)


def _info(tokenizer: BertTokenizer, blocks: int) -> TokenBlocksInfo:
    from staticlm.data import vocabulary_sha256

    return TokenBlocksInfo(
        text_file='a.txt',
        tokenizer='tokenizer',
        tokenizer_revision=None,
        vocab_size=len(tokenizer),
        vocab_sha256=vocabulary_sha256(tokenizer),
        block_size=4,
        add_special_tokens=True,
        keep_linebreaks=True,
        preprocessing_num_workers=None,
        blocks=blocks,
    )


def test_an_id_outside_the_vocabulary_is_refused_in_the_blocks_read(tmp_path: Path, tokenizer: BertTokenizer) -> None:
    rows = Dataset.from_dict({'input_ids': [[2, 5, 6, 3], [2, 7, V, 3]]})
    save_token_blocks(rows, _info(tokenizer, 2), tmp_path / 'bad')

    with pytest.raises(ValueError, match=f'the token blocks hold id {V}, outside the vocabulary of {V} tokens'):
        read_token_blocks([str(tmp_path / 'bad')], tokenizer, 4, True, None)
    assert read_token_blocks([str(tmp_path / 'bad')], tokenizer, 4, True, 1)['input_ids'] == [[2, 5, 6, 3]]


def test_a_directory_without_its_info_or_with_other_blocks_is_refused(
    tmp_path: Path, tokenizer: BertTokenizer
) -> None:
    rows = Dataset.from_dict({'input_ids': [[2, 5, 6, 3], [2, 7, 8, 3]]})
    rows.save_to_disk(tmp_path / 'plain')
    save_token_blocks(rows, _info(tokenizer, 3), tmp_path / 'short')

    with pytest.raises(FileNotFoundError, match=f'plain has no {TOKEN_BLOCKS_INFO}'):
        read_token_blocks([str(tmp_path / 'plain')], tokenizer, 4, True, None)
    with pytest.raises(ValueError, match=f'short holds 2 blocks, but its {TOKEN_BLOCKS_INFO} says 3'):
        read_token_blocks([str(tmp_path / 'short')], tokenizer, 4, True, None)


@pytest.mark.parametrize(
    'fields',
    [
        {'train_file': 'train.txt'},
        {'validation_file': 'valid.txt'},
        {'dataset_name': 'org/corpus'},
        {'streaming': True},
        {'packing': True},
        {'preprocessing_num_workers': 2},
        {'overwrite_cache': True},
        {'keep_linebreaks': False},
        {'validation_split_percentage': 10},
    ],
)
def test_token_blocks_are_not_combined_with_the_arguments_of_text(fields: dict[str, Any]) -> None:
    name = next(iter(fields))
    with pytest.raises(ValueError, match=rf"\['{name}'\] read or cut text, so are not combined with token block"):
        DataTrainingArguments(train_blocks=['blocks'], **fields)
    if name != 'train_file':
        with pytest.raises(ValueError, match=rf"\['{name}'\] read or cut text"):
            DataArguments(validation_blocks=['blocks'], **fields)


def test_training_on_text_with_validation_blocks_is_refused() -> None:
    with pytest.raises(ValueError, match=r"\['train_file'\] read or cut text"):
        DataTrainingArguments(train_file='train.txt', validation_blocks=['blocks'])


def test_a_split_without_token_blocks_is_refused_when_the_other_has_some(tokenizer: BertTokenizer) -> None:
    args = DataTrainingArguments(train_blocks=['blocks'])
    with pytest.raises(ValueError, match='the run reads token blocks, so needs validation_blocks for its validation'):
        load_blocks(args, 'validation', tokenizer, 8, None)
