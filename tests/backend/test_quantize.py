"""`export_dynamic_quantized_onnx_model`: which matrices become int8, how the file loads, and when it is refused."""

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from huggingface_hub.errors import LocalEntryNotFoundError
from transformers.pytorch_utils import Conv1D

from staticlm import StaticLMForCausalLM, StaticLMGenerator, export_dynamic_quantized_onnx_model, export_onnx_model
from staticlm.backend.onnx import ONNX_OPSET, OnnxBackend
from staticlm.backend.quantize import QuantizedLayers
from tests.backend.models import BODIES, H, S, V, prompt, save_model
from tests.backend.test_onnx import retrain, serve_as_hub, step_logits

onnx = pytest.importorskip('onnx')
pytest.importorskip('onnxruntime')
pytest.importorskip('onnxscript')


def int8_matrices(path: Path) -> tuple[int, list[tuple[int, ...]]]:
    """The number of `MatMulInteger` nodes of the graph at `path`, and the sorted shapes of its int8 matrices."""
    graph = onnx.load(path).graph
    shapes = [tuple(t.dims) for t in graph.initializer if t.data_type == onnx.TensorProto.INT8 and len(t.dims) == 2]
    return sum(n.op_type == 'MatMulInteger' for n in graph.node), sorted(shapes)


def linear_matrices(model: StaticLMForCausalLM, output: str) -> list[tuple[int, ...]]:
    """The `(in, out)` shapes of every matrix that multiplies the hidden states in `model`: its linear layers, GPT-2's
    `Conv1D` layers and the output layer's learned table, which is not a module of its own."""
    shapes = [(m.in_features, m.out_features) for m in model.modules() if isinstance(m, torch.nn.Linear)]
    shapes += [tuple(m.weight.shape) for m in model.modules() if isinstance(m, Conv1D)]
    if output == 'small_only':
        shapes.append((S, V))
    return sorted(shapes)


OUTPUT_LAYER = {'learned': [(H, V)], 'small_only': [(S, V)]}
"""The `(in, out)` shape of the output layer's matrix in the models of `tests.backend.models`."""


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
    assert int8_matrices(path) == (len(expected), expected)
    graph = onnx.load(path).graph
    tables = {n.input[0] for n in graph.node if n.op_type == 'Gather'}
    assert {t.data_type for t in graph.initializer if t.name in tables} == {onnx.TensorProto.FLOAT}
    assert onnx.load(path).opset_import[0].version == ONNX_OPSET
    file_name = f'onnx/model_qint8_{layers}.onnx'
    generator = StaticLMGenerator.from_pretrained(str(tmp_path), backend='onnx', model_kwargs={'file_name': file_name})
    ids = prompt().numpy()
    assert generator.generate(ids, max_new_tokens=20).shape == (2, ids.shape[1] + 20)
    tokens = StaticLMGenerator.from_pretrained(str(tmp_path), backend='onnx').generate(ids, max_new_tokens=20)
    float_scores = step_logits(OnnxBackend.from_pretrained(str(tmp_path)), tokens, ids.shape[1])
    int8_scores = step_logits(generator.backend, tokens, ids.shape[1])
    # Per-tensor int8 weights and uint8 activations each round to 1/255 of their range, and the errors add up over the
    # layers: on these random weights a score moved by at most 1.5% of the scores' spread (0.3% to 1.5% over these 8
    # cases), and by 65% to 99% when the scores were shuffled. 5% fails a wrong graph, not the rounding.
    spread = float_scores.max() - float_scores.min()
    assert np.abs(int8_scores - float_scores).max() <= 0.05 * spread


def test_a_file_suffix_names_the_file(tmp_path: Path) -> None:
    save_model(tmp_path)

    export_dynamic_quantized_onnx_model(str(tmp_path), file_suffix='int8_head')

    assert sorted(p.name for p in (tmp_path / 'onnx').iterdir()) == [
        'export_config.json', 'model.onnx', 'model_int8_head.onnx',
    ]  # fmt: skip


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

    def by_float_names(model_input: Path, model_output: Path, **kwargs: Any) -> None:
        # The mistake to guard against: naming the nodes of the float graph, whose Gemm nodes the quantizer renames.
        names = [n.name for n in onnx.load(model_input).graph.node if n.op_type in ('MatMul', 'Gemm')]
        quantize_dynamic(model_input, model_output, **kwargs | {'nodes_to_quantize': names})

    save_model(tmp_path, 'gpt2')
    monkeypatch.setattr('onnxruntime.quantization.quantize_dynamic', by_float_names)

    with pytest.raises(ValueError, match=r'the quantizer made 2 of the 10 selected matrices int8 \(layers=.linear.\)'):
        export_dynamic_quantized_onnx_model(str(tmp_path), layers='linear')
    assert not (tmp_path / 'onnx' / 'model_qint8_linear.onnx').exists()


def test_a_graph_without_an_output_layer_is_an_error(tmp_path: Path) -> None:
    save_model(tmp_path)
    export_onnx_model(str(tmp_path))
    helper = onnx.helper
    x = helper.make_tensor_value_info('x', onnx.TensorProto.FLOAT, ['batch', V])
    logits = helper.make_tensor_value_info('logits', onnx.TensorProto.FLOAT, ['batch', V])
    graph = helper.make_graph([helper.make_node('Identity', ['x'], ['logits'])], 'other', [x], [logits])
    onnx.save(
        helper.make_model(graph, opset_imports=[helper.make_opsetid('', ONNX_OPSET)]), tmp_path / 'onnx/model.onnx'
    )

    with pytest.raises(ValueError, match='no MatMul has a weight of 60 columns, the vocabulary size'):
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
        'staticlm.backend.quantize.StaticLMForCausalLM.from_pretrained', lambda repo_id, **kwargs: load(hub)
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

    monkeypatch.setattr('staticlm.backend.onnx.hf_hub_download', cached_weights_only)
    monkeypatch.setattr('staticlm.backend.quantize.StaticLMForCausalLM.from_pretrained', export)

    with pytest.raises(LocalEntryNotFoundError):
        export_dynamic_quantized_onnx_model('user/model', push_to_hub=True)
