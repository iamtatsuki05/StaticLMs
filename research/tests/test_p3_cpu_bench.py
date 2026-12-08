"""`research/tools/p3_cpu_bench.py` on a tiny saved model."""

import argparse
import csv
import importlib.util
import json
from collections import Counter
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

from staticlms import StaticLMConfig
from staticlms.backend.onnx import OnnxBackend
from staticlms_research.block_sampler import Commit, OnnxDenoiser, ar_generate, block_generate
from staticlms_research.scaling import SIZE, Size
from tests.backend.models import V, save_model

for module in ('onnx', 'onnxruntime', 'onnxscript'):
    pytest.importorskip(module)


def load_tool() -> ModuleType:
    path = Path(__file__).parents[1] / 'tools' / 'p3_cpu_bench.py'
    spec = importlib.util.spec_from_file_location('p3_cpu_bench', path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


tool = load_tool()


def test_a_tiny_run_writes_one_row_per_value_and_round(tmp_path: Path) -> None:
    save_model(tmp_path / 'saved', 'lfm2')
    argv = [str(tmp_path / 'out'), '--sizes', '--model', f'tiny={tmp_path / "saved"}', '--context', '6']
    argv += ['--blocks', '2', '4', '--drafts', '2', '--calls_per_block', '1', '2', '--prompt', '4', '--new', '8']
    argv += ['--rounds', '2', '--repeats', '1', '--work', str(tmp_path / 'work')]

    assert tool.main(argv) == 0

    with (tmp_path / 'out' / 'p3cpu.csv').open() as f:
        rows = list(csv.DictReader(f))
    cells = Counter((r['what'], r['positions'], r['calls']) for r in rows)
    expected = {('ar', '1', '1'): 2, ('verify', '3', '1'): 2, ('sample', '1', '0'): 2, ('gen_ar', '1', '1'): 2}
    expected |= {(what, size, '1'): 2 for what in ('denoise', 'fused') for size in '24'}
    expected |= {(what, size, calls): 2 for what in ('gen_bd', 'gen_bdmax') for size in '24' for calls in '12'}
    assert cells == expected
    assert all(0 < float(r['ms']) < 1e4 for r in rows)
    assert {r['body'] for r in rows} == {'lfm2'}
    # Without --batch the output is what it was: no batched file, no batch among the arguments.
    assert list(rows[0]) == tool.FIELDS and not (tmp_path / 'out' / 'p3batch.csv').exists()
    assert 'batch' not in json.loads((tmp_path / 'out' / 'run.json').read_text())['arguments']


def test_a_batched_run_times_each_number_of_sequences(tmp_path: Path) -> None:
    save_model(tmp_path / 'saved', 'llama')
    argv = [str(tmp_path / 'out'), '--sizes', '--model', f'tiny={tmp_path / "saved"}', '--context', '6']
    argv += ['--blocks', '2', '--drafts', '2', '--calls_per_block', '1', '--prompt', '4', '--new', '8']
    argv += ['--rounds', '2', '--repeats', '1', '--work', str(tmp_path / 'work'), '--batch', '1', '3']

    assert tool.main(argv) == 0

    assert not (tmp_path / 'out' / 'p3cpu.csv').exists()
    with (tmp_path / 'out' / 'p3batch.csv').open() as f:
        rows = list(csv.DictReader(f))
    assert list(rows[0]) == tool.BATCH_FIELDS
    cells = Counter((r['what'], r['positions'], r['calls'], r['batch']) for r in rows)
    expected = {('ar', '1', '1'), ('verify', '3', '1'), ('sample', '1', '0'), ('gen_ar', '1', '1')}
    expected |= {('denoise', '2', '1'), ('fused', '2', '1'), ('gen_bd', '2', '1')}
    assert cells == {(*cell, batch): 2 for cell in expected for batch in '13'}
    for r in rows:
        if r['what'].startswith('gen_'):
            assert float(r['tokens_per_s']) == pytest.approx(int(r['batch']) * 1000 / float(r['ms']))
        else:
            assert r['tokens_per_s'] == ''
    assert json.loads((tmp_path / 'out' / 'run.json').read_text())['arguments']['batch'] == [1, 3]


def test_a_generations_ms_is_per_token_of_one_sequence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    save_model(tmp_path / 'saved', 'llama')
    monkeypatch.setattr(tool, 'median_ms', lambda fn, repeats: 80.0)  # every timed value takes 80 ms
    argv = [str(tmp_path / 'out'), '--sizes', '--model', f'tiny={tmp_path / "saved"}', '--context', '6']
    argv += ['--blocks', '2', '--calls_per_block', '1', '--prompt', '4', '--new', '8', '--rounds', '1']
    argv += ['--work', str(tmp_path / 'work'), '--batch', '1', '4']

    assert tool.main(argv) == 0

    with (tmp_path / 'out' / 'p3batch.csv').open() as f:
        gens = [r for r in csv.DictReader(f) if r['what'].startswith('gen_')]
    assert {r['batch'] for r in gens} == {'1', '4'}
    for r in gens:  # 8 tokens of each of B sequences in 80 ms
        assert float(r['ms']) == 10.0 and float(r['tokens_per_s']) == pytest.approx(int(r['batch']) * 100)


@pytest.mark.parametrize('batches', [['0'], ['2', '2']])
def test_a_batch_is_distinct_positive_numbers(tmp_path: Path, batches: list[str]) -> None:
    with pytest.raises(SystemExit):
        tool.main([str(tmp_path / 'out'), '--batch', *batches])


@pytest.fixture
def float_backend(tmp_path: Path) -> OnnxBackend:
    """A tiny Llama model's float32 graph that scores chosen positions."""
    save_model(tmp_path / 'saved', 'llama')
    directory = tool.save_model('tiny', str(tmp_path / 'saved'), 'llama', tmp_path / 'work')
    return OnnxBackend.from_pretrained(str(directory))


ARGS = argparse.Namespace(prompt=4, new=8, blocks=[2], calls_per_block=[1])
MASK = 4


def test_one_sequence_draws_as_before(float_backend: OnnxBackend) -> None:
    gens = tool.generations(float_backend, ARGS, V, MASK)
    prompt = np.random.default_rng(1).integers(5, V, (1, ARGS.prompt))
    float_backend.reset()
    before = ar_generate(float_backend.logits, prompt, ARGS.new, np.random.default_rng(0))
    np.testing.assert_array_equal(gens['gen_ar', 1, 1](), before)
    for what, commit in (('gen_bd', Commit(calls=1, by='sample')), ('gen_bdmax', Commit(calls=1, by='max'))):
        denoiser = OnnxDenoiser(float_backend, 2)
        before = block_generate(denoiser, prompt, ARGS.new, 2, MASK, commit, np.random.default_rng(0))[0]
        np.testing.assert_array_equal(gens[what, 2, 1]()[0], before)


def test_each_row_of_a_batch_decodes_as_its_sequence_alone(float_backend: OnnxBackend) -> None:
    batched = {key: fn() for key, fn in tool.generations(float_backend, ARGS, V, MASK, 3).items()}
    assert set(batched) == {('gen_ar', 1, 1), ('gen_bd', 2, 1)}
    prompts = np.random.default_rng(1).integers(5, V, (3, ARGS.prompt))
    for row in range(3):
        stream = np.random.default_rng(0 if row == 0 else (0, row))
        float_backend.reset()
        alone = ar_generate(float_backend.logits, prompts[row : row + 1], ARGS.new, stream)
        np.testing.assert_array_equal(batched['gen_ar', 1, 1][row], alone[0])
        stream = np.random.default_rng(0 if row == 0 else (0, row))
        denoiser = OnnxDenoiser(float_backend, 2)
        alone = block_generate(denoiser, prompts[row : row + 1], ARGS.new, 2, MASK, Commit(calls=1), stream)[0]
        np.testing.assert_array_equal(batched['gen_bd', 2, 1][0][row], alone[0])
    # The rows are different sequences, not copies of one.
    assert len({tuple(row) for row in batched['gen_ar', 1, 1]}) == 3


def test_the_batched_calls_score_every_row(float_backend: OnnxBackend) -> None:
    one = {key: fn() for key, fn in tool.calls(float_backend, V, 6, [2], 2, 1).items()}
    three = {key: fn() for key, fn in tool.calls(float_backend, V, 6, [2], 2, 3).items()}
    assert set(one) == set(three) == {('ar', 1), ('denoise', 2), ('fused', 2), ('verify', 3)}
    for key, scores in three.items():
        assert scores.shape[0] == 3 and scores.shape[1:] == one[key].shape[1:]


def test_a_ladder_model_is_saved_again_for_another_body(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(tool.SIZE, 'T', Size('T', 64, 2))
    monkeypatch.setattr(tool, 'export_onnx_model', lambda *args, **kwargs: None)

    # A second run on the same work directory, with each body again.
    saved = [tool.save_model('T', 'T', body, tmp_path / 'work') for body in ('llama', 'lfm2', 'llama', 'lfm2')]

    bodies = [StaticLMConfig.from_pretrained(str(directory)).get_text_config().model_type for directory in saved]
    assert bodies == ['llama', 'lfm2', 'llama', 'lfm2'] and saved[:2] == saved[2:]


def test_the_llama_ladder_config_is_p1s_llama_body() -> None:
    text = tool.llama_config(SIZE['S2'])['text_config']
    assert text['model_type'] == 'llama' and text['intermediate_size'] == SIZE['S2'].intermediate
    assert text['num_key_value_heads'] == text['num_attention_heads'] == 4 and 'layer_types' not in text
