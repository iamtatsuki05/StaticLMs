import csv
import json
import math
from pathlib import Path

import pytest
from test_export import make_run
from transformers import AutoTokenizer, PreTrainedTokenizerBase

from staticlms.data import DataArguments
from staticlms_research.characters import bits_per_character, character_counts, main
from staticlms_research.export import export
from tests.text_data import save_tokenizer


def _tokenizer(directory: Path, vocab_size: int = 40) -> PreTrainedTokenizerBase:
    save_tokenizer(directory, vocab_size)
    return AutoTokenizer.from_pretrained(directory)  # the fast tokenizer, which gives offsets


def _counts(tmp_path: Path, lines: list[str], block_size: int, count: int | None = None) -> dict:
    (tmp_path / 'dev.txt').write_text(''.join(f'{line}\n' for line in lines))
    args = DataArguments(validation_file=str(tmp_path / 'dev.txt'), block_size=block_size)
    return character_counts(_tokenizer(tmp_path / 'tokenizer'), args, block_size, count)


def test_each_scored_token_counts_the_characters_since_the_token_before_it(tmp_path: Path) -> None:
    # [CLS] w0 w1 [SEP] [CLS] w2 [SEP] in blocks of 3: the last [SEP] is dropped, and each block's first token is
    # read but not scored. Characters: w0 2, ' w1' 3, w2 2, the special tokens none.
    counts = _counts(tmp_path, ['w0 w1', 'w2'], 3)

    assert (counts['blocks'], counts['scored_tokens']) == (2, 4)
    assert counts['scored_characters'] == (2 + 3) + (0 + 2)
    assert (counts['token_characters'], counts['text_characters']) == (7, 9)  # the two line breaks are not tokens


def test_a_texts_tokens_add_up_to_the_text_without_its_trailing_whitespace(tmp_path: Path) -> None:
    lines = [' '.join(f'w{(i * 7 + j) % 35}' for j in range(i % 9 + 1)) + '  ' for i in range(40)]
    counts = _counts(tmp_path, lines, 8)
    assert counts['token_characters'] == sum(len(line.rstrip()) for line in lines)
    assert 0 < counts['scored_characters'] < counts['token_characters']


def test_the_count_keeps_the_evaluations_first_blocks(tmp_path: Path) -> None:
    lines = ['w0 w1 w2 w3'] * 30
    assert _counts(tmp_path, lines, 4, count=5)['blocks'] == 5


def test_bits_per_character_is_the_summed_loss_over_the_scored_characters() -> None:
    counts = {
        'validation_file': 'dev.parquet',
        'block_size': 2048,
        'blocks': 1007,
        'scored_tokens': 1007 * 2047,
        'scored_characters': 9_000_000,
    }
    evaluation = {
        'validation_file': 'data/dev.parquet',
        'block_size': 2048,
        'num_blocks': 1007,
        'metrics': {'ce': {'mean': 3.5}},
    }
    expected = 3.5 * 1007 * 2047 / (math.log(2) * 9_000_000)
    assert bits_per_character(evaluation, counts) == pytest.approx(expected)
    with pytest.raises(ValueError, match='the run scored 1008 blocks of 2048'):
        bits_per_character(evaluation | {'num_blocks': 1008}, counts)
    for other in ({'validation_file': 'another.parquet'}, {'validation_blocks': ['d/007'], 'join_token_blocks': True}):
        with pytest.raises(ValueError, match='the count is of 1007 blocks of 2048 cut from dev.parquet'):
            bits_per_character(evaluation | other, counts)


def test_the_export_adds_bits_per_character_from_the_count_of_the_runs_tokenizer(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    outputs = tmp_path / 'root' / 'outputs'
    make_run(outputs, 'p1_S0', tmp_path)
    _tokenizer(outputs / 'p1_S0')
    (tmp_path / 'dev.txt').write_text('w0 w1 w2\n' * 400)
    main(
        ['--tokenizer', str(outputs / 'p1_S0'), '--validation_file', str(tmp_path / 'dev.txt'), '--block_size', '512']
    )
    counts = json.loads(capsys.readouterr().out)
    assert counts['blocks'] == 3 and counts['validation_file'] == 'dev.txt'  # 2,000 tokens: 3 blocks of 512
    assert (counts['add_special_tokens'], counts['max_eval_samples']) == (True, None)
    eval_json = outputs / 'p1_S0' / 'eval.json'
    eval_json.write_text(
        json.dumps(json.loads(eval_json.read_text()) | {'num_blocks': 3, 'validation_file': str(tmp_path / 'dev.txt')})
    )

    path = export(tmp_path / 'root', tmp_path / 'paper', 't', characters=[counts])

    [row] = list(csv.DictReader(path.open()))
    assert float(row['bits_per_character']) == pytest.approx(
        4.2 * 3 * 511 / (math.log(2) * counts['scored_characters'])
    )
    assert row['vocab_sha256'] == counts['vocab_sha256']
    other_tokenizer = counts | {'vocab_sha256': 'another tokenizer'}
    other_blocks = counts | {'block_size': 2048}
    for given in ([other_tokenizer], [other_blocks], [counts, counts]):
        with pytest.raises(ValueError, match='character counts were made with its tokenizer .* give exactly one'):
            export(tmp_path / 'root', tmp_path / 'paper', 't', characters=given)
    path = export(tmp_path / 'root', tmp_path / 'paper', 't', characters=[other_blocks, counts])  # the one it scored
    [again] = list(csv.DictReader(path.open()))
    assert again['bits_per_character'] == row['bits_per_character']
    plain = list(csv.DictReader(export(tmp_path / 'root', tmp_path / 'paper', 't').open()))
    assert 'bits_per_character' not in plain[0]  # without counts, the table as before
