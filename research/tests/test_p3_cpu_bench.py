"""`research/tools/p3_cpu_bench.py` on a tiny saved model."""

import csv
import importlib.util
from collections import Counter
from pathlib import Path
from types import ModuleType

import pytest

from staticlm import StaticLMConfig
from staticlm_research.scaling import SIZE, Size
from tests.backend.models import save_model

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
