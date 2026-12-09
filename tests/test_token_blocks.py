import json
import os
import pickle
import shlex
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pytest
from datasets import Dataset, List, Value, load_from_disk
from transformers import BertTokenizer

import staticlms.data
from staticlms.cli.arguments import DataTrainingArguments, TokenizeArguments
from staticlms.cli.tokenize import tokenize
from staticlms.data import (
    TOKEN_BLOCKS_INFO,
    TOKEN_BLOCKS_VERIFIED,
    DataArguments,
    TokenBlocksInfo,
    compact_token_blocks,
    load_blocks,
    load_raw_dataset,
    read_joined_token_blocks,
    read_token_blocks,
    save_token_blocks,
    token_id_type,
    tokenize_into_blocks,
    verify_token_blocks,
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
    assert {path.name for path in directory.glob('*.json')} == {
        TOKEN_BLOCKS_INFO,
        TOKEN_BLOCKS_VERIFIED,
        'dataset_info.json',
        'state.json',
    }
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
    with pytest.raises(ValueError, match='made for another run: block_size 8 where the run has 12$'):
        read_token_blocks([directory], tokenizer, 12, True, None)
    with pytest.raises(ValueError, match='block_size 8 where the run has 16; join_token_blocks true reads 2 of its'):
        read_token_blocks([directory], tokenizer, 16, True, None)
    with pytest.raises(ValueError, match='made for another run: add_special_tokens True where the run has False$'):
        read_token_blocks([directory], tokenizer, 8, False, None)


def _info(tokenizer: BertTokenizer, blocks: int) -> TokenBlocksInfo:
    from staticlms.data import vocabulary_sha256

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

    with pytest.raises(ValueError, match=f'hold id {V}, outside the vocabulary of {V} tokens'):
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


def _joined(blocks: list[list[int]]) -> list[int]:
    return [token for block in blocks for token in block]


def _batch_tokens(text: Path, tokenizer: BertTokenizer) -> list[list[int]]:
    """The tokens of each batch of 1,000 texts of `text`, special tokens included, as `group_texts` concatenates them."""
    lines = text.read_text().splitlines()
    ids = tokenizer(lines, return_attention_mask=False, return_token_type_ids=False)['input_ids']
    return [[token for row in ids[start : start + 1000] for token in row] for start in range(0, len(ids), 1000)]


def test_joined_blocks_are_the_text_cut_at_the_larger_size_except_at_the_seams(
    tmp_path: Path, tokenizer: BertTokenizer
) -> None:
    text = _write_lines(tmp_path / 'train.txt', 4500, seed=3)
    stored = _text_blocks(text, tokenizer, block_size=4)
    joined = list(
        read_joined_token_blocks([str(_tokenize(tmp_path, text, 'a', block_size=4))], tokenizer, 16, True, None)
    )

    assert len(joined) == len(stored) // 4
    assert [row['input_ids'].tolist() for row in joined] == [
        _joined(stored[4 * i : 4 * i + 4]) for i in range(len(joined))
    ]
    assert isinstance(joined[0]['input_ids'], np.ndarray) and joined[0]['input_ids'].dtype == np.int64

    # Within the first batch of 1,000 texts, the blocks are those of the text cut at 16.
    batches = _batch_tokens(text, tokenizer)
    cut_at_16 = _text_blocks(text, tokenizer, block_size=16)
    first = len(batches[0]) // 16
    assert [row['input_ids'].tolist() for row in joined[:first]] == cut_at_16[:first]

    # Everywhere, a block is a run of the texts' tokens, except where it spans the end of a batch whose last
    # len % 4 tokens (fewer than a stored block, the last text's [SEP] among them) were dropped.
    stream = [token for batch in batches for token in batch]
    kept: list[int] = []  # the position in `stream` of each token of the stored blocks
    ends: list[tuple[int, int]] = []  # each batch end inside a joined block: its position in the kept tokens, dropped
    for batch, tokens in enumerate(batches):
        start = sum(map(len, batches[:batch]))
        whole = len(tokens) // 4 * 4
        kept += range(start, start + whole)
        if len(tokens) % 4 and len(kept) % 16:
            ends.append((len(kept), len(tokens) % 4))
    seams = []
    for i, row in enumerate(joined):
        positions = kept[16 * i : 16 * i + 16]
        assert row['input_ids'].tolist() == [stream[p] for p in positions]
        gaps = [j for j in range(1, 16) if positions[j] != positions[j - 1] + 1]
        if gaps:
            (gap,) = gaps
            dropped = positions[gap] - positions[gap - 1] - 1
            assert 1 <= dropped < 4 and stream[positions[gap] - 1] == tokenizer.sep_token_id
            assert row['input_ids'][gap] == tokenizer.cls_token_id
            seams.append((16 * i + gap, dropped))
    assert seams == [end for end in ends if end[0] < 16 * len(joined)]
    assert len(seams) >= 2


def test_each_directory_gives_the_floor_of_its_blocks_over_k_and_no_block_spans_two(
    tmp_path: Path, tokenizer: BertTokenizer
) -> None:
    texts = [_write_lines(tmp_path / f'{name}.txt', lines, seed=4) for lines, name in ((300, 'a'), (310, 'b'))]
    directories = [str(_tokenize(tmp_path, text, text.stem, block_size=4)) for text in texts]
    stored = [_text_blocks(text, tokenizer, block_size=4) for text in texts]
    assert all(len(blocks) % 4 for blocks in stored)  # each directory leaves blocks out

    def read(count: int | None) -> list[list[int]]:
        return [row['input_ids'].tolist() for row in read_joined_token_blocks(directories, tokenizer, 16, True, count)]

    expected = [_joined(blocks[4 * i : 4 * i + 4]) for blocks in stored for i in range(len(blocks) // 4)]
    assert len(expected) == len(stored[0]) // 4 + len(stored[1]) // 4
    assert read(None) == expected
    assert read(len(stored[0]) // 4 + 2) == expected[: len(stored[0]) // 4 + 2]
    assert read(3) == expected[:3]
    assert read(10**6) == expected


def test_joined_blocks_pickle_without_their_data(tmp_path: Path, tokenizer: BertTokenizer) -> None:
    directory = str(_tokenize(tmp_path, _write_lines(tmp_path / 'a.txt', 3000, seed=0), 'a', block_size=4))
    blocks = read_joined_token_blocks([directory], tokenizer, 16, True, None)
    data = pickle.dumps(blocks)
    assert len(data) < 16 * len(blocks) / 4  # a dataloader worker gets the memory map, not a copy
    copy = pickle.loads(data)
    assert len(copy) == len(blocks) and np.array_equal(copy[len(blocks) - 1]['input_ids'], blocks[-1]['input_ids'])
    with pytest.raises(IndexError):
        blocks[len(blocks)]


def test_a_block_size_that_is_not_a_multiple_of_the_stored_one_is_refused(
    tmp_path: Path, tokenizer: BertTokenizer
) -> None:
    directory = str(_tokenize(tmp_path, _write_lines(tmp_path / 'a.txt', 30, seed=1), 'a', block_size=4))
    for block_size in (10, 2):
        with pytest.raises(ValueError, match=f'blocks of 4 tokens, so cannot be joined into blocks of {block_size}'):
            read_joined_token_blocks([directory], tokenizer, block_size, True, None)
    eight = str(_tokenize(tmp_path, _write_lines(tmp_path / 'b.txt', 30, seed=1), 'b'))
    with pytest.raises(ValueError, match=r'blocks of different sizes \[4, 8\]'):
        read_joined_token_blocks([directory, eight], tokenizer, 16, True, None)
    with pytest.raises(ValueError, match='made for another run: add_special_tokens True where the run has False$'):
        read_joined_token_blocks([directory], tokenizer, 16, False, None)


def test_join_token_blocks_needs_token_block_directories() -> None:
    with pytest.raises(ValueError, match='join_token_blocks joins the blocks of token block directories'):
        DataArguments(validation_file='valid.txt', join_token_blocks=True)
    assert DataTrainingArguments(train_blocks=['a'], validation_blocks=['b'], join_token_blocks=True)


def test_an_id_outside_the_vocabulary_is_refused_in_the_joined_blocks_read(
    tmp_path: Path, tokenizer: BertTokenizer
) -> None:
    good, bad = [2, 5, 6, 3], [2, 7, V, 3]
    for name, rows in (('last', [good, good, good, bad, good]), ('unread', [good, good, good, good, bad])):
        save_token_blocks(Dataset.from_dict({'input_ids': rows}), _info(tokenizer, 5), tmp_path / name)

    with pytest.raises(ValueError, match=f'hold id {V}, outside the vocabulary of {V} tokens'):
        read_joined_token_blocks([str(tmp_path / 'last')], tokenizer, 16, True, None)
    # The fifth block joins no block of 16, so it is not read, also when another directory follows it.
    unread = str(tmp_path / 'unread')
    assert len(read_joined_token_blocks([unread], tokenizer, 16, True, None)) == 1
    assert len(read_joined_token_blocks([unread, unread], tokenizer, 16, True, None)) == 2


def test_a_verified_directory_is_not_read_again_until_its_files_change(
    tmp_path: Path, tokenizer: BertTokenizer
) -> None:
    rows = Dataset.from_dict({'input_ids': [[2, 5, 6, 3], [2, 7, 8, 3]]})
    save_token_blocks(rows, _info(tokenizer, 2), tmp_path / 'a')
    directory = str(tmp_path / 'a')
    assert verify_token_blocks(directory).largest_id == 8
    assert read_token_blocks([directory], tokenizer, 4, True, None)['input_ids'] == [[2, 5, 6, 3], [2, 7, 8, 3]]

    # The reader takes the largest id from the record, not from the blocks.
    record_file = tmp_path / 'a' / TOKEN_BLOCKS_VERIFIED
    record = json.loads(record_file.read_text())
    record_file.write_text(json.dumps(record | {'largest_id': V}))
    with pytest.raises(ValueError, match=f'hold id {V}, outside the vocabulary of {V} tokens'):
        read_token_blocks([directory], tokenizer, 4, True, None)
    with pytest.raises(ValueError, match=f'hold id {V}, outside the vocabulary'):
        read_joined_token_blocks([directory], tokenizer, 8, True, None)

    # A file written again after the record stops the run instead of being trusted or read silently.
    record_file.write_text(json.dumps(record))
    arrow = next((tmp_path / 'a').glob('*.arrow'))
    os.utime(arrow, ns=(arrow.stat().st_atime_ns, arrow.stat().st_mtime_ns + 1))
    with pytest.raises(ValueError, match=f'from its {TOKEN_BLOCKS_VERIFIED}: read all its blocks again'):
        read_token_blocks([directory], tokenizer, 4, True, None)

    # A cache file that datasets adds beside the data files does not count; an unreadable record stops the run.
    os.utime(arrow, ns=(arrow.stat().st_atime_ns, record['files'][arrow.name][1]))
    (tmp_path / 'a' / 'cache-0123456789abcdef.arrow').write_bytes(b'')
    assert len(read_token_blocks([directory], tokenizer, 4, True, None)) == 2
    record_file.write_text('')
    with pytest.raises(ValueError, match=f'{TOKEN_BLOCKS_VERIFIED} cannot be read'):
        read_token_blocks([directory], tokenizer, 4, True, None)


def test_staticlms_tokenize_verifies_what_it_writes(tmp_path: Path, tokenizer: BertTokenizer) -> None:
    directory = _tokenize(tmp_path, _write_lines(tmp_path / 'a.txt', 30, seed=1), 'a')
    record = json.loads((directory / TOKEN_BLOCKS_VERIFIED).read_text())
    assert record['largest_id'] == max(max(block) for block in _text_blocks(tmp_path / 'a.txt', tokenizer))
    assert set(record['files']) == {path.name for path in directory.glob('*.arrow')}


def test_the_command_to_verify_again_runs_for_any_directory_name(tmp_path: Path, tokenizer: BertTokenizer) -> None:
    rows = Dataset.from_dict({'input_ids': [[2, 5, 6, 3]]})
    directory = tmp_path / 'it\'s "a" $HOME'
    save_token_blocks(rows, _info(tokenizer, 1), directory)
    (directory / TOKEN_BLOCKS_VERIFIED).write_text('')
    with pytest.raises(ValueError, match='python -c') as error:
        read_token_blocks([str(directory)], tokenizer, 4, True, None)
    command = (
        str(error.value).split('read all its blocks again with ', 1)[1].removesuffix(', or write the directory again')
    )
    subprocess.run(f'{shlex.quote(sys.executable)} {command.removeprefix("python ")}', shell=True, check=True)
    assert json.loads((directory / TOKEN_BLOCKS_VERIFIED).read_text())['largest_id'] == 6


def _batch_rows(directory: Path) -> list[list[int]]:
    """The rows of each record batch of each data file of `directory`."""
    files = [entry['filename'] for entry in json.loads((directory / 'state.json').read_text())['_data_files']]
    return [
        [batch.num_rows for batch in pa.ipc.open_stream(pa.memory_map(str(directory / name))).read_all().to_batches()]
        for name in files
    ]


def test_token_blocks_are_written_in_large_record_batches(tmp_path: Path, tokenizer: BertTokenizer) -> None:
    text = _write_lines(tmp_path / 'train.txt', 2500, seed=0)
    directory = _tokenize(tmp_path, text, 'train', block_size=4)
    assert _batch_rows(directory) == [[len(_text_blocks(text, tokenizer, block_size=4))]]  # 1,000 rows each before


def _write_in_batches(directory: Path, rows: int) -> None:
    """Write the data files of `directory` again in batches of `rows` rows, as an earlier version wrote them."""
    for entry in json.loads((directory / 'state.json').read_text())['_data_files']:
        path = directory / entry['filename']
        table = pa.ipc.open_stream(pa.memory_map(str(path))).read_all().combine_chunks()
        other = path.with_name('rewrite.arrow')
        with pa.OSFile(str(other), 'wb') as sink, pa.ipc.new_stream(sink, table.schema) as writer:
            for batch in table.to_batches(max_chunksize=rows):
                writer.write_batch(batch)
        other.replace(path)


@pytest.mark.parametrize('verified', [True, False])
def test_compacting_a_directory_keeps_its_rows_and_its_record(
    tmp_path: Path, tokenizer: BertTokenizer, monkeypatch: pytest.MonkeyPatch, verified: bool
) -> None:
    monkeypatch.setattr(staticlms.data, 'BATCH_ROWS', 1000)
    rows = np.random.default_rng(0).integers(2, V, (2500, 4)).tolist()
    directory = tmp_path / 'old'
    Dataset.from_dict({'input_ids': rows}).save_to_disk(directory, num_shards=2)
    (directory / TOKEN_BLOCKS_INFO).write_text(_info(tokenizer, 2500).model_dump_json())
    _write_in_batches(directory, 100)
    if verified:
        verify_token_blocks(str(directory))
    assert _batch_rows(directory) == [[100] * 12 + [50], [100] * 12 + [50]]

    with monkeypatch.context() as patch:
        if verified:
            # A valid record is carried over file by file: the blocks are not read again.
            patch.setattr(staticlms.data, '_largest_id', lambda blocks: pytest.fail('read the blocks again'))
        kept = compact_token_blocks(str(directory))
    assert _batch_rows(directory) == [[1000, 250], [1000, 250]]
    assert read_token_blocks([str(directory)], tokenizer, 4, True, None)['input_ids'] == rows
    assert json.loads((directory / TOKEN_BLOCKS_VERIFIED).read_text())['largest_id'] == max(map(max, rows))
    # The old files stay beside the new ones, for a run that still reads them, until they are deleted.
    assert sorted(Path(path).name for path in kept) == [
        'data-00000-of-00002.arrow.uncompacted',
        'data-00001-of-00002.arrow.uncompacted',
    ]
    assert all(Path(path).stat().st_size > 0 for path in kept)
    assert compact_token_blocks(str(directory)) == []  # nothing left to do
