"""`export_dynamic_quantized_onnx_model`: which matrices become int8, how the file loads, and when it is refused."""

import hashlib
import json
import logging
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from huggingface_hub.errors import LocalEntryNotFoundError
from transformers.pytorch_utils import Conv1D

from staticlms import StaticLMForCausalLM, StaticLMGenerator, export_dynamic_quantized_onnx_model, export_onnx_model
from staticlms.backend.onnx import ONNX_OPSET, OnnxBackend
from staticlms.backend.quantize import QuantizedLayers
from tests.backend.models import BODIES, D, H, S, V, prompt, save_model
from tests.backend.test_onnx import record_sessions, retrain, serve_as_hub, step_logits

onnx = pytest.importorskip('onnx')
pytest.importorskip('onnxruntime')
pytest.importorskip('onnxscript')


def int8_matrices(path: Path) -> tuple[int, list[tuple[int, ...]]]:
    """The number of `MatMulInteger` nodes of the graph at `path`, and the sorted shapes of its int8 matrices."""
    graph = onnx.load(path).graph
    shapes = [tuple(t.dims) for t in graph.initializer if t.data_type == onnx.TensorProto.INT8 and len(t.dims) == 2]
    return sum(n.op_type == 'MatMulInteger' for n in graph.node), sorted(shapes)


def quantized_tables(path: Path) -> list[tuple[int, ...]]:
    """The shapes of the tables of the graph at `path` that are not float32: the tensors with a row per token, and the
    tensors a Gather reads directly (the position table). quantize_dynamic stores a quantized table as uint8."""
    graph = onnx.load(path).graph
    gathered = {n.input[0] for n in graph.node if n.op_type == 'Gather'}
    return [
        tuple(t.dims)
        for t in graph.initializer
        if (t.dims[:1] == [V] or t.name in gathered) and t.data_type != onnx.TensorProto.FLOAT
    ]


def linear_matrices(model: StaticLMForCausalLM, output: str) -> list[tuple[int, ...]]:
    """The `(in, out)` shapes of every matrix that multiplies the hidden states in `model`: its linear layers, GPT-2's
    `Conv1D` layers and the output layer's learned table, which is not a module of its own."""
    shapes = [(m.in_features, m.out_features) for m in model.modules() if isinstance(m, torch.nn.Linear)]
    shapes += [tuple(m.weight.shape) for m in model.modules() if isinstance(m, Conv1D)]
    if output == 'small_only':
        shapes.append((S, V))
    return sorted(shapes)


OUTPUT_LAYER = {
    'learned': [(H, V)],
    'small_only': [(S, V)],
    'static': [(D, V)],
    'static_init': [(D, V)],
    'static_small': [(S, V), (D, V)],
}
"""The sorted `(in, out)` shapes of the output layer's matrices in the models of `tests.backend.models`."""


@pytest.mark.parametrize('layers', ['output', 'linear'])
@pytest.mark.parametrize('output', ['learned', 'small_only'])
@pytest.mark.parametrize('body', sorted(BODIES))
def test_the_selected_matrices_are_int8_and_the_file_generates(
    tmp_path: Path, body: str, output: str, layers: QuantizedLayers
) -> None:
    model = save_model(tmp_path, body, output)

    export_dynamic_quantized_onnx_model(str(tmp_path), layers=layers)

    path = tmp_path / 'onnx' / f'model_qint8_{layers}.onnx'
    expected = OUTPUT_LAYER[output] if layers == 'output' else linear_matrices(model, output)
    assert quantized_tables(path) == []
    assert int8_matrices(path) == (len(expected), expected)
    assert onnx.load(path).opset_import[0].version == ONNX_OPSET
    file_name = f'onnx/model_qint8_{layers}.onnx'
    generator = StaticLMGenerator.from_pretrained(str(tmp_path), backend='onnx', model_kwargs={'file_name': file_name})
    ids = prompt().numpy()
    assert generator.generate(ids, max_new_tokens=20).shape == (2, ids.shape[1] + 20)
    tokens = StaticLMGenerator.from_pretrained(str(tmp_path), backend='onnx').generate(ids, max_new_tokens=20)
    float_scores = step_logits(OnnxBackend.from_pretrained(str(tmp_path)), tokens, ids.shape[1])
    int8_scores = step_logits(generator.backend, tokens, ids.shape[1])
    # Per-tensor int8 weights and uint8 activations each round to 1/255 of their range, and the errors add up over the
    # layers: on these random weights a score moved by at most 2.1% of the scores' spread, and by 65% to 99% when the
    # scores were shuffled. 5% catches gross errors, such as scores that do not follow the float graph's; which
    # matrices are int8 is pinned by the exact shapes above, and a scale a few percent off would pass.
    spread = float_scores.max() - float_scores.min()
    assert np.abs(int8_scores - float_scores).max() <= 0.05 * spread


@pytest.mark.parametrize(
    ('body', 'output'),
    # Two output matrices; scores against the input's own table; a trained copy of the table.
    [('gpt2', 'static_small'), ('llama', 'static'), ('gpt2', 'static_init')],
)
def test_the_output_layer_of_a_static_output_is_int8_and_its_tables_are_not(
    tmp_path: Path, body: str, output: str
) -> None:
    save_model(tmp_path, body, output)

    export_dynamic_quantized_onnx_model(str(tmp_path))

    path = tmp_path / 'onnx' / 'model_qint8_output.onnx'
    assert int8_matrices(path) == (len(OUTPUT_LAYER[output]), OUTPUT_LAYER[output])
    assert quantized_tables(path) == []
    file_name = {'file_name': 'onnx/model_qint8_output.onnx'}
    generator = StaticLMGenerator.from_pretrained(str(tmp_path), backend='onnx', model_kwargs=file_name)
    assert generator.generate(prompt().numpy(), max_new_tokens=5).shape == (2, 10)


@pytest.mark.parametrize(
    ('body', 'width'), [('gpt2', {'n_inner': V}), ('llama', {'intermediate_size': V})], ids=['gpt2', 'llama']
)
def test_a_body_layer_as_wide_as_the_vocabulary_stays_float(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, body: str, width: dict[str, int]
) -> None:
    monkeypatch.setitem(BODIES, body, BODIES[body] | width)
    save_model(tmp_path, body)

    export_dynamic_quantized_onnx_model(str(tmp_path))

    assert int8_matrices(tmp_path / 'onnx' / 'model_qint8_output.onnx') == (1, OUTPUT_LAYER['learned'])


def test_an_existing_float_export_is_quantized_as_it_is(tmp_path: Path) -> None:
    save_model(tmp_path)
    export_onnx_model(str(tmp_path))
    float_graph = (tmp_path / 'onnx' / 'model.onnx').read_bytes()

    export_dynamic_quantized_onnx_model(str(tmp_path))
    export_dynamic_quantized_onnx_model(str(tmp_path))

    assert (tmp_path / 'onnx' / 'model.onnx').read_bytes() == float_graph
    assert int8_matrices(tmp_path / 'onnx' / 'model_qint8_output.onnx') == (1, OUTPUT_LAYER['learned'])


def test_an_unknown_layers_value_is_an_error(tmp_path: Path) -> None:
    save_model(tmp_path)
    with pytest.raises(ValueError, match=r"layers must be 'output' or 'linear', not 'tables'"):
        export_dynamic_quantized_onnx_model(str(tmp_path), layers='tables')  # type: ignore[arg-type]
    assert not (tmp_path / 'onnx').exists()


def test_a_selection_the_quantizer_shrinks_is_an_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from onnxruntime.quantization import quantize_dynamic

    def two_only(model_input: Path, model_output: Path, **kwargs: Any) -> None:
        # A quantizer that leaves some selected matrices alone, as quantize_dynamic does with the nodes of a Gemm when
        # they are named as in the float graph, which it renames.
        names = [n.name for n in onnx.load(model_input).graph.node if n.op_type in ('MatMul', 'Gemm')]
        quantize_dynamic(model_input, model_output, **kwargs | {'nodes_to_quantize': names[:2]})

    save_model(tmp_path, 'gpt2')
    monkeypatch.setattr('onnxruntime.quantization.quantize_dynamic', two_only)

    with pytest.raises(ValueError, match=r'the quantizer made 2 of the 10 selected matrices int8 \(layers=.linear.\)'):
        export_dynamic_quantized_onnx_model(str(tmp_path), layers='linear')
    assert not (tmp_path / 'onnx' / 'model_qint8_linear.onnx').exists()


def test_a_graph_without_an_output_layer_is_an_error(tmp_path: Path) -> None:
    save_model(tmp_path)
    export_onnx_model(str(tmp_path))
    helper = onnx.helper
    x = helper.make_tensor_value_info('x', onnx.TensorProto.FLOAT, ['batch', H])
    logits = helper.make_tensor_value_info('logits', onnx.TensorProto.FLOAT, ['batch', V])
    weight = helper.make_tensor('w', onnx.TensorProto.FLOAT, [H, V], np.zeros(H * V).tolist())
    # A matrix of a column per token, but another layer between it and the scores.
    nodes = [helper.make_node('MatMul', ['x', 'w'], ['h']), helper.make_node('Tanh', ['h'], ['logits'])]
    graph = helper.make_graph(nodes, 'other', [x], [logits], [weight])
    onnx.save(
        helper.make_model(graph, opset_imports=[helper.make_opsetid('', ONNX_OPSET)]), tmp_path / 'onnx/model.onnx'
    )

    with pytest.raises(ValueError, match='no MatMul with a weight leads to the logits through Gather and Add'):
        export_dynamic_quantized_onnx_model(str(tmp_path))


def test_a_quantized_file_of_other_weights_is_refused(tmp_path: Path) -> None:
    save_model(tmp_path)
    export_dynamic_quantized_onnx_model(str(tmp_path))
    kwargs = {'file_name': 'onnx/model_qint8_output.onnx'}
    retrain(tmp_path)

    with pytest.raises(ValueError, match='was exported from other weights than its model.safetensors'):
        StaticLMGenerator.from_pretrained(str(tmp_path), backend='onnx', model_kwargs=kwargs)
    # Exporting the float graph again records the new weights, which the quantized file was not made from.
    export_onnx_model(str(tmp_path))
    with pytest.raises(ValueError, match="was quantized from other weights than 'onnx/export_config.json' records"):
        StaticLMGenerator.from_pretrained(str(tmp_path), backend='onnx', model_kwargs=kwargs)
    export_dynamic_quantized_onnx_model(str(tmp_path))
    StaticLMGenerator.from_pretrained(str(tmp_path), backend='onnx', model_kwargs=kwargs)


def test_a_quantized_file_of_an_earlier_graph_format_is_refused(tmp_path: Path) -> None:
    save_model(tmp_path)
    export_dynamic_quantized_onnx_model(str(tmp_path))
    path = tmp_path / 'onnx' / 'model_qint8_output.onnx'
    # As a file quantized before the format was recorded, which a float export afterwards leaves as it was.
    quantized = onnx.load(path)
    props = {p.key: p.value for p in quantized.metadata_props if p.key != 'staticlm_graph_format'}
    del quantized.metadata_props[:]
    onnx.helper.set_model_props(quantized, props)
    onnx.save(quantized, path)

    with pytest.raises(ValueError, match='was quantized from a graph of format 1, not 2; quantize it again'):
        StaticLMGenerator.from_pretrained(str(tmp_path), backend='onnx', model_kwargs={'quantize': 'output'})


def files(directory: Path) -> dict[str, bytes]:
    return {p.relative_to(directory).as_posix(): p.read_bytes() for p in sorted(directory.rglob('*')) if p.is_file()}


@pytest.mark.parametrize('layers', ['output', 'linear'])
def test_quantize_runs_the_saved_file_that_file_name_names(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, layers: QuantizedLayers
) -> None:
    save_model(tmp_path)
    export_dynamic_quantized_onnx_model(str(tmp_path), layers=layers)
    sessions = record_sessions(monkeypatch)

    with caplog.at_level(logging.WARNING, logger='staticlms.backend.onnx'):
        OnnxBackend.from_pretrained(str(tmp_path), quantize=layers)
        OnnxBackend.from_pretrained(str(tmp_path), file_name=f'onnx/model_qint8_{layers}.onnx')

    assert [r.message for r in caplog.records if r.name.startswith('staticlms')] == []
    assert sessions[0]['path'] == sessions[1]['path'] == str(tmp_path / 'onnx' / f'model_qint8_{layers}.onnx')


@pytest.mark.parametrize('float_export', ['saved', 'missing'])
@pytest.mark.parametrize('layers', ['output', 'linear'])
def test_a_missing_quantized_file_is_made_in_memory_as_the_saved_one_would_be(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, layers: QuantizedLayers, float_export: str
) -> None:
    model = tmp_path / 'model'
    save_model(model)
    if float_export == 'saved':
        export_onnx_model(str(model))
    before = files(model)
    with caplog.at_level(logging.WARNING, logger='staticlms.backend.onnx'):
        in_memory = OnnxBackend.from_pretrained(str(model), quantize=layers)

    assert files(model) == before
    assert f"No 'onnx/model_qint8_{layers}.onnx' found in {str(model)!r}. Quantizing the model to int8." in caplog.text
    assert f'Do so with `export_dynamic_quantized_onnx_model({str(model)!r}, layers={layers!r})`.' in caplog.text
    saved = tmp_path / 'saved'
    shutil.copytree(model, saved)
    export_dynamic_quantized_onnx_model(str(saved), layers=layers)
    tokens = prompt(length=12).numpy()
    expected = step_logits(OnnxBackend.from_pretrained(str(saved), quantize=layers), tokens, prefill=5)
    np.testing.assert_array_equal(step_logits(in_memory, tokens, prefill=5), expected)


def test_a_hub_model_is_quantized_in_memory_without_writing_to_the_served_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    save_model(tmp_path)
    export_onnx_model(str(tmp_path))
    serve_as_hub(monkeypatch, tmp_path, hashlib.sha256((tmp_path / 'model.safetensors').read_bytes()).hexdigest())
    before = files(tmp_path)

    with caplog.at_level(logging.WARNING, logger='staticlms.backend.onnx'):
        OnnxBackend.from_pretrained('user/model', quantize='output')

    assert files(tmp_path) == before
    call = "export_dynamic_quantized_onnx_model('user/model', layers='output', push_to_hub=True, create_pr=True)"
    assert f'Do so with `{call}` and merging the pull request.' in caplog.text


def test_quantize_with_a_file_name_or_an_unknown_value_is_an_error(tmp_path: Path) -> None:
    save_model(tmp_path)
    with pytest.raises(ValueError, match="not both: quantize='output' runs 'onnx/model_qint8_output.onnx'"):
        OnnxBackend.from_pretrained(str(tmp_path), quantize='output', file_name='onnx/model_qint8_output.onnx')
    with pytest.raises(ValueError, match=r"quantize must be 'output' or 'linear', not 'tables'"):
        OnnxBackend.from_pretrained(str(tmp_path), quantize='tables')  # type: ignore[arg-type]
    assert not (tmp_path / 'onnx').exists()


def test_quantize_with_export_ignores_the_saved_files(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    model = tmp_path / 'model'
    save_model(model)
    export_dynamic_quantized_onnx_model(str(model))
    retrain(model)
    before = files(model)

    with caplog.at_level(logging.WARNING, logger='staticlms.backend.onnx'):
        in_memory = OnnxBackend.from_pretrained(str(model), quantize='output', export=True)

    assert files(model) == before
    assert 'Quantizing' not in caplog.text
    assert 'Saving the quantized ONNX model is heavily recommended' in caplog.text
    fresh = tmp_path / 'fresh'
    shutil.copytree(model, fresh)
    shutil.rmtree(fresh / 'onnx')
    export_dynamic_quantized_onnx_model(str(fresh))
    tokens = prompt(length=12).numpy()
    expected = step_logits(OnnxBackend.from_pretrained(str(fresh), quantize='output'), tokens, prefill=5)
    np.testing.assert_array_equal(step_logits(in_memory, tokens, prefill=5), expected)


def test_quantize_refuses_a_saved_file_of_other_weights(tmp_path: Path) -> None:
    save_model(tmp_path)
    export_dynamic_quantized_onnx_model(str(tmp_path))
    retrain(tmp_path)
    export_onnx_model(str(tmp_path))

    with pytest.raises(ValueError, match="was quantized from other weights than 'onnx/export_config.json' records"):
        StaticLMGenerator.from_pretrained(str(tmp_path), backend='onnx', model_kwargs={'quantize': 'output'})


def test_a_stale_float_export_is_not_quantized(tmp_path: Path) -> None:
    save_model(tmp_path)
    export_onnx_model(str(tmp_path))
    retrain(tmp_path)

    with pytest.raises(ValueError, match='was exported from other weights than its model.safetensors'):
        export_dynamic_quantized_onnx_model(str(tmp_path))
    assert not (tmp_path / 'onnx' / 'model_qint8_output.onnx').exists()


def test_export_without_push_needs_a_local_directory(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match='is not a local directory; to export a Hub model, pass push_to_hub=True'):
        export_dynamic_quantized_onnx_model(str(tmp_path / 'missing'))
    save_model(tmp_path)
    with pytest.raises(ValueError, match='create_pr needs push_to_hub=True'):
        export_dynamic_quantized_onnx_model(str(tmp_path), create_pr=True)


@pytest.mark.parametrize('on_the_hub', ['float-export', 'weights-only'])
def test_export_to_the_hub_uploads_what_it_wrote(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, on_the_hub: str
) -> None:
    hub = tmp_path / 'hub'
    save_model(hub)
    if on_the_hub == 'float-export':
        export_onnx_model(str(hub))
    weights_sha256 = hashlib.sha256((hub / 'model.safetensors').read_bytes()).hexdigest()
    serve_as_hub(monkeypatch, hub, weights_sha256)
    load = StaticLMForCausalLM.from_pretrained
    monkeypatch.setattr(
        'staticlms.backend.quantize.StaticLMForCausalLM.from_pretrained', lambda repo_id, **kwargs: load(hub)
    )
    uploads: list[dict[str, Any]] = []

    def upload_folder(self: object, **kwargs: Any) -> None:
        folder = Path(kwargs['folder_path'])
        uploads.append(kwargs | {'files': sorted(p.name for p in folder.iterdir())})
        # Upload into the served files, so that the quantized file loads from "the Hub" below.
        (hub / 'onnx').mkdir(exist_ok=True)
        for p in folder.iterdir():
            (hub / 'onnx' / p.name).write_bytes(p.read_bytes())

    monkeypatch.setattr('huggingface_hub.HfApi.upload_folder', upload_folder)

    export_dynamic_quantized_onnx_model('user/model', layers='linear', push_to_hub=True, create_pr=True)

    assert len(uploads) == 1
    assert uploads[0]['repo_id'] == 'user/model'
    assert uploads[0]['path_in_repo'] == 'onnx'
    assert uploads[0]['create_pr'] is True
    exported = ['export_config.json', 'model.onnx'] if on_the_hub == 'weights-only' else []
    assert uploads[0]['files'] == sorted([*exported, 'model_qint8_linear.onnx'])
    config = json.loads((hub / 'onnx' / 'export_config.json').read_text())
    assert config['weights_sha256'] == weights_sha256
    OnnxBackend.from_pretrained('user/model', file_name='onnx/model_qint8_linear.onnx')


def test_an_unreachable_hub_is_an_error_not_an_export(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    save_model(tmp_path)

    def cached_weights_only(repo_id: str, filename: str, **kwargs: Any) -> str:
        # The weights are in the cache; whether the repository has onnx/model.onnx is unknown offline.
        if filename == 'model.safetensors':
            return str(tmp_path / filename)
        raise LocalEntryNotFoundError('offline and not in the cache')

    def export(*args: Any) -> None:
        raise AssertionError('exported although the Hub could not be reached')

    monkeypatch.setattr('staticlms.backend.onnx.hf_hub_download', cached_weights_only)
    monkeypatch.setattr('staticlms.backend.quantize.StaticLMForCausalLM.from_pretrained', export)

    with pytest.raises(LocalEntryNotFoundError):
        export_dynamic_quantized_onnx_model('user/model', push_to_hub=True)


def test_quantizing_a_local_directory_without_an_export_writes_the_float_export_too(tmp_path: Path) -> None:
    save_model(tmp_path)
    before = {p.name for p in tmp_path.iterdir()}

    export_dynamic_quantized_onnx_model(str(tmp_path), layers='output')

    assert {p.name for p in tmp_path.iterdir()} == before | {'onnx'}
    assert sorted(p.name for p in (tmp_path / 'onnx').iterdir()) == [
        'export_config.json',
        'model.onnx',
        'model_qint8_output.onnx',
    ]
    config = json.loads((tmp_path / 'onnx' / 'export_config.json').read_text())
    assert config['weights_sha256'] == hashlib.sha256((tmp_path / 'model.safetensors').read_bytes()).hexdigest()
