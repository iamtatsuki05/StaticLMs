"""Controls that change every ordinary token's input row, even for two tokens."""

import json
from pathlib import Path

import numpy as np
import pytest
from safetensors.numpy import load_file, save_file

from staticlms.static_table import file_sha256, read_static_table
from staticlms_research.stratified_table import main
from tests.text_data import FIRST_WORD_ID, save_tokenizer


def _table(folder: Path, n: int, seed: int = 0) -> None:
    folder.mkdir()
    save_tokenizer(folder, n)
    rows = np.random.default_rng(seed).standard_normal((n, 8)).astype(np.float32)
    save_file({'embeddings': rows}, folder / 'model.safetensors')


def test_permutation_depends_on_token_ids_and_seed_only(tmp_path: Path) -> None:
    mappings = []
    for i, seed in enumerate([12, 12, 42]):
        src, dst = tmp_path / f'source{i}', tmp_path / f'output{i}'
        _table(src, 40, i)
        main([str(dst), '--static_model', str(src), '--seed', str(seed), '--derange_non_special'])
        record = json.loads((dst / 'stratified_table.json').read_text())
        assert record['special_ids'] == list(range(FIRST_WORD_ID))
        assert record['seed'] == seed and record['bins'] is None
        assert record['tokenizer_sha256'] == file_sha256(src / 'tokenizer.json') == file_sha256(dst / 'tokenizer.json')
        permutation = record['permutation']
        assert sorted(permutation) == list(range(40))
        assert [j for j, k in enumerate(permutation) if j == k] == list(range(FIRST_WORD_ID))
        table = read_static_table(src / 'model.safetensors').numpy()
        np.testing.assert_array_equal(load_file(dst / 'model.safetensors')['embeddings'], table[permutation])
        mappings.append(permutation)
    assert mappings[0] == mappings[1] != mappings[2]


def test_derangement_needs_two_ordinary_tokens(tmp_path: Path) -> None:
    src = tmp_path / 'source'
    _table(src, FIRST_WORD_ID + 1)
    dst = tmp_path / 'output'
    with pytest.raises(ValueError, match='at least two'):
        main([str(dst), '--static_model', str(src), '--derange_non_special'])
    assert not dst.exists()


def test_mismatched_vocabulary_is_rejected(tmp_path: Path) -> None:
    src = tmp_path / 'source'
    _table(src, 10)
    save_tokenizer(src, 11)
    with pytest.raises(ValueError, match='rows'):
        main([str(tmp_path / 'output'), '--static_model', str(src), '--derange_non_special'])


@pytest.mark.parametrize('in_place', [True, False])
def test_derangement_does_not_overwrite_a_model(tmp_path: Path, in_place: bool) -> None:
    source = tmp_path / 'input'
    _table(source, 40)
    destination = source if in_place else tmp_path / 'existing'
    if not in_place:
        _table(destination, 40, seed=1)
    before = {f.name: file_sha256(f) for f in destination.iterdir()}
    with pytest.raises(ValueError, match='empty output directory'):
        main([str(destination), '--static_model', str(source), '--derange_non_special'])
    assert before == {f.name: file_sha256(f) for f in destination.iterdir()}
