import csv
import importlib.util
import json
from collections import Counter
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest
import torch

from staticlms import export_dynamic_quantized_onnx_model, export_onnx_model
from tests.backend.models import V, save_model

onnx = pytest.importorskip('onnx')
ort = pytest.importorskip('onnxruntime')
pytest.importorskip('onnxscript')
OnnxBackend = pytest.importorskip('staticlms.backend.onnx').OnnxBackend


def load_tool() -> ModuleType:
    path = Path(__file__).parents[1] / 'tools' / 'block_call_bench.py'
    spec = importlib.util.spec_from_file_location('block_call_bench', path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


tool = load_tool()


def run(tmp_path: Path) -> int:
    for name in ('a', 'b'):
        model = save_model(tmp_path / f'saved_{name}', body='lfm2')
        # At the initial scale a wrong attention mask moves the scores by less than a step of the int8 output layer's
        # input, so the check could not see it.
        with torch.no_grad():
            for weight in model.model.text_model.parameters():
                weight.mul_(20 if weight.dim() > 1 else 1)
        model.save_pretrained(tmp_path / f'saved_{name}')
    argv = [str(tmp_path / 'out'), '--model', f'a={tmp_path / "saved_a"}', '--model', f'b={tmp_path / "saved_b"}']
    argv += ['--threads', '1', '--contexts', '4', '8', '--positions', '1', '2', '--rounds', '2', '--calls', '1']
    return int(tool.main([*argv, '--vocab', '60', '--work', str(tmp_path / 'work')]))


def test_two_models_and_two_block_lengths_write_one_row_per_value_and_round(tmp_path: Path) -> None:
    assert run(tmp_path) == 0
    with (tmp_path / 'out' / 'blockcall.csv').open() as f:
        rows = list(csv.DictReader(f))
    cells = Counter((r['model'], r['what'], r['context'], r['positions']) for r in rows)
    expected = {(m, 'step', c, n): 2 for m in 'ab' for c in '48' for n in '12'}
    expected |= {(m, 'output', '0', n): 2 for m in 'ab' for n in '12'}
    expected |= {(m, 'library', c, '1'): 2 for m in 'ab' for c in '48'}
    expected |= {('', 'sample', '0', n): 2 for n in ('1', '4', '16')}
    assert cells == expected
    assert all(0 < float(r['ms']) < 1e4 for r in rows)
    with (tmp_path / 'out' / 'profile.csv').open() as f:
        runs = {(r['model'], r['context'], r['positions']) for r in csv.DictReader(f) if r['op'] == 'run'}
    assert runs == {(m, '8', n) for m in 'ab' for n in '12'}
    record = (tmp_path / 'out' / 'run.json').read_text()
    assert json.loads(record)['failed_checks'] == 0
    assert str(tmp_path) not in record


def test_a_call_that_scores_otherwise_than_the_library_fails_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Every new position sees the later ones too: the tuned call no longer scores as the library's causal step.
    monkeypatch.setattr(tool, 'causal_bias', lambda length: np.zeros((1, length, length), np.float32))
    assert run(tmp_path) == 1


def test_sampling_draws_the_token_whose_cumulative_probability_first_exceeds_the_uniform_number() -> None:
    logits = np.log(np.array([[0.25, 0.75], [0.25, 0.75], [0.25, 0.75], [0.5, 0.5]], np.float32))
    logits = np.concatenate([logits, np.full((4, 1), -np.inf, np.float32)], axis=1)
    draws = tool.sample(logits, np.array([0.2, 0.3, 0.999, 0.6]))
    assert draws.tolist() == [0, 1, 1, 1]


def test_the_output_layer_scores_every_row_with_int8_weights(tmp_path: Path) -> None:
    model = save_model(tmp_path / 'saved', body='lfm2')
    tool.output_layer(tmp_path / 'saved', tmp_path / 'output.onnx')
    assert any(t.data_type == onnx.TensorProto.INT8 for t in onnx.load(tmp_path / 'output.onnx').graph.initializer)
    output = tool.Output(ort.InferenceSession(str(tmp_path / 'output.onnx')), 3, V)
    output()
    weight, bias = model.lm_head.weight.detach().numpy(), model.lm_head.bias.detach().numpy()
    expected = output.x @ weight.T + bias
    assert output.y.shape == (3, V)
    np.testing.assert_allclose(output.y, expected, atol=0.02 * np.abs(expected).max())


def test_the_timed_output_layer_is_the_step_graphs_own_int8_layer(tmp_path: Path) -> None:
    save_model(tmp_path / 'saved', body='lfm2')
    export_onnx_model(str(tmp_path / 'saved'))
    export_dynamic_quantized_onnx_model(str(tmp_path / 'saved'), layers='output')
    tool.output_layer(tmp_path / 'saved', tmp_path / 'output.onnx')

    def quantized(path: Path) -> tuple[list[np.ndarray], list[str]]:
        graph = onnx.load(path).graph
        arrays = {i.name: onnx.numpy_helper.to_array(i) for i in graph.initializer}
        (weight,) = [name for name in arrays if name.endswith('_quantized')]
        stem = weight.removesuffix('_quantized')
        ops = [n.op_type for n in graph.node if 'Quantize' in n.op_type or 'Integer' in n.op_type]
        return [arrays[stem + suffix] for suffix in ('_quantized', '_scale', '_zero_point')], ops

    library, library_ops = quantized(tmp_path / 'saved' / 'onnx' / 'model_qint8_output.onnx')
    timed, timed_ops = quantized(tmp_path / 'output.onnx')
    assert timed_ops == library_ops
    for a, b in zip(timed, library, strict=True):
        assert a.dtype == b.dtype
        np.testing.assert_array_equal(a, b)


def test_a_tuned_call_leaves_the_cache_that_reading_its_tokens_leaves(tmp_path: Path) -> None:
    save_model(tmp_path / 'saved', body='lfm2')
    session = OnnxBackend.from_pretrained(str(tmp_path / 'saved'), quantize='output', export=True).session
    ids = np.random.default_rng(0).integers(0, V, (1, 4))
    step = tool.Step(session, tool.prefill(session, ids), 4, 3, V)
    step()
    expected = tool.prefill(session, np.concatenate([ids, step.input_ids], axis=1))
    for past, state, conv in zip(step.past, expected, step.conv, strict=True):
        np.testing.assert_allclose(past if conv else past[:, :, 4:7], state if conv else state[:, :, 4:7], atol=1e-5)


def test_every_session_of_a_run_spins_alike(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # The step's and the output layer's times are added and subtracted, so their sessions must wait alike, and asleep:
    # they alternate call by call.
    settings = []
    session = ort.InferenceSession
    timing = [True]

    def recording(path: str, options: Any = None, **kwargs: Any) -> Any:
        if timing[0]:
            try:
                settings.append(options.get_session_config_entry('session.intra_op.allow_spinning'))
            except RuntimeError:
                settings.append('default')
        return session(path, options, **kwargs)

    def untimed(export: Any) -> Any:
        # The exports check their graphs in sessions of their own, which time nothing.
        def exporting(*args: Any, **kwargs: Any) -> Any:
            timing[0] = False
            try:
                return export(*args, **kwargs)
            finally:
                timing[0] = True

        return exporting

    monkeypatch.setattr(ort, 'InferenceSession', recording)
    for name in ('export_onnx_model', 'export_dynamic_quantized_onnx_model'):
        monkeypatch.setattr(tool, name, untimed(getattr(tool, name)))

    assert run(tmp_path) == 0
    assert len(settings) > 2 and set(settings) == {'0'}
