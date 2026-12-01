from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from safetensors.numpy import save_file
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.processors import TemplateProcessing

from staticlm.data.prepare import PrepareArguments, parse_arguments, prepare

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
            output_dir=str(tmp_path / 'out'),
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


def test_special_tokens_surround_every_text(tmp_path: Path) -> None:
    directory = tmp_path / 'static'
    make_static_model(directory)
    tokenizer = Tokenizer.from_file(str(directory / 'tokenizer.json'))
    tokenizer.post_processor = TemplateProcessing(single='the $A mat', special_tokens=[('the', 4), ('mat', 2)])
    # The ids in the template are not the vocabulary's ('the' is 1, 'mat' is 5), as in the potion tokenizers.
    tokenizer.save(str(directory / 'tokenizer.json'))
    (tmp_path / 'train.txt').write_text('cat sat\n\non\n')
    settings = PrepareArguments(
        output_dir=str(tmp_path / 'out'),
        static_model=str(directory),
        dataset_name='text',
        dataset_config=None,
        data_files={'train': str(tmp_path / 'train.txt')},
        splits={'train': 'train'},
    )

    assert prepare(settings) == {'train': 3}
    assert prepare(replace(settings, add_special_tokens=True)) == {'train': 7}
    np.testing.assert_array_equal(np.fromfile(tmp_path / 'out' / 'train.bin', dtype=np.uint16), [1, 2, 3, 5, 1, 4, 5])


def test_mappings_come_from_the_config_file_and_unknown_keys_are_rejected(tmp_path: Path) -> None:
    config = tmp_path / 'prepare.yaml'
    config.write_text("output_dir: out\nsplits: {valid: validation}\n")
    args = parse_arguments([str(config), '--static_model', 'local'])
    assert (args.splits, args.static_model) == ({'valid': 'validation'}, 'local')
    config.write_text('output_dir: out\ntext_columns: text\n')
    with pytest.raises(ValueError, match=r"not used by the HfArgumentParser: \['text_columns'\]"):
        parse_arguments([str(config)])


@pytest.mark.parametrize(
    ('line', 'expected'),
    [('splits: [train]', r'splits must be dict\[str, str\]'), ('add_special_tokens: "yes"', 'must be bool')],
)
def test_a_file_value_of_the_wrong_type_is_an_error(tmp_path: Path, line: str, expected: str) -> None:
    config = tmp_path / 'prepare.yaml'
    config.write_text(f'output_dir: out\n{line}\n')
    with pytest.raises(ValueError, match=expected):
        parse_arguments([str(config)])
