from pathlib import Path

import numpy as np
import pytest
from safetensors.numpy import save_file
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace

from staticlm.data.prepare import PrepareArguments, prepare

VOCAB = {'[UNK]': 0, 'the': 1, 'cat': 2, 'sat': 3, 'on': 4, 'mat': 5}


def make_static_model(directory: Path) -> np.ndarray:
    directory.mkdir()
    tokenizer = Tokenizer(WordLevel(VOCAB, unk_token='[UNK]'))
    tokenizer.pre_tokenizer = Whitespace()
    tokenizer.save(str(directory / 'tokenizer.json'))
    table = np.random.default_rng(0).standard_normal((len(VOCAB), 4)).astype(np.float32)
    save_file({'embeddings': table}, str(directory / 'model.safetensors'))
    return table


def test_prepare_writes_table_and_token_files(tmp_path: Path) -> None:
    table = make_static_model(tmp_path / 'static')
    (tmp_path / 'train.txt').write_text('the cat sat\n\n   \non the mat\n')
    (tmp_path / 'valid.txt').write_text('the dog\n')

    counts = prepare(
        PrepareArguments(
            output_dir=tmp_path / 'out',
            static_model=str(tmp_path / 'static'),
            dataset_name='text',
            dataset_config=None,
            data_files={'train': str(tmp_path / 'train.txt'), 'validation': str(tmp_path / 'valid.txt')},
            splits={'train': 'train', 'valid': 'validation'},
        )
    )

    assert counts == {'train': 6, 'valid': 2}
    np.testing.assert_array_equal(np.load(tmp_path / 'out' / 'table.npy'), table)
    np.testing.assert_array_equal(np.fromfile(tmp_path / 'out' / 'train.bin', dtype=np.uint16), [1, 2, 3, 4, 1, 5])
    np.testing.assert_array_equal(np.fromfile(tmp_path / 'out' / 'valid.bin', dtype=np.uint16), [1, 0])


def test_document_separator_follows_every_text(tmp_path: Path) -> None:
    make_static_model(tmp_path / 'static')
    (tmp_path / 'train.txt').write_text('the cat sat\n\non the mat\n')
    settings = PrepareArguments(
        output_dir=tmp_path / 'out',
        static_model=str(tmp_path / 'static'),
        dataset_name='text',
        dataset_config=None,
        data_files={'train': str(tmp_path / 'train.txt')},
        splits={'train': 'train'},
    )

    assert prepare(settings.model_copy(update={'document_separator': 'mat'})) == {'train': 8}
    np.testing.assert_array_equal(
        np.fromfile(tmp_path / 'out' / 'train.bin', dtype=np.uint16), [1, 2, 3, 5, 4, 1, 5, 5]
    )
    with pytest.raises(ValueError, match='document_separator'):
        prepare(settings.model_copy(update={'document_separator': '[SEP]'}))
