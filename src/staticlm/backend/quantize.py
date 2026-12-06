"""`export_dynamic_quantized_onnx_model`: the exported ONNX graph with int8 weights, for the `onnx` backend."""

import os
import tempfile
from pathlib import Path
from typing import Any, get_args

from staticlm.backend.onnx import (
    _INSTALL,
    EXPORT_CONFIG_NAME,
    ONNX_DIR,
    ONNX_FILE_NAME,
    ONNX_FORMAT,
    QUANTIZED_FORMAT_KEY,
    QUANTIZED_FROM_KEY,
    QuantizedLayers,
    _check_export_config,
    _export,
    _optional_file,
    _quantized_file,
    _weights_sha256,
    _write_or_push,
)
from staticlm.models.static_lm import StaticLMForCausalLM


def _import_quantization() -> tuple[Any, Any, Any]:
    try:
        import onnx
        from onnxruntime.quantization import QuantType, quantize_dynamic
    except ImportError as e:
        raise ImportError(f'quantizing an ONNX model needs onnx and onnxruntime: {_INSTALL}') from e
    return onnx, QuantType, quantize_dynamic


def _output_layer(graph: Any, weights: dict[str, tuple[int, ...]]) -> list[Any]:
    """The MatMul nodes with a weight from which the graph's `logits` follow through Gather (the last position) and
    Add (a bias, or the two parts of `static_small`) nodes alone: the output layer's matrices."""
    producer = {output: node for node in graph.node for output in node.output}
    found, names = [], ['logits']
    while names:
        node = producer.get(names.pop())
        if node is None:
            continue
        if node.op_type == 'MatMul' and node.input[1] in weights:
            found.append(node)
        elif node.op_type == 'Gather':
            names.append(node.input[0])
        elif node.op_type == 'Add':
            names.extend(name for name in node.input if name not in weights)
    return found


def _quantize(float_path: Path, path: Path, layers: QuantizedLayers, weights_sha256: str | None) -> None:
    """Write to `path` the graph at `float_path` with the weights of the selected matrices in int8, and record in its
    metadata the SHA-256 of the weights it comes from.

    Raises:
        ValueError: `weights_sha256` is `None`, the output layer is not found, or the quantizer made other matrices
            int8 than those selected.
    """
    if weights_sha256 is None:
        raise ValueError(
            f'{float_path.parent / EXPORT_CONFIG_NAME} records no weights SHA-256; export the model again'
        )
    onnx, quant_type, quantize = _import_quantization()
    graph = onnx.load(float_path).graph
    weights = {t.name: tuple(t.dims) for t in graph.initializer}
    selected = [n for n in graph.node if n.op_type in ('MatMul', 'Gemm') and n.input[1] in weights]
    nodes_to_quantize = None
    if layers == 'output':
        selected = _output_layer(graph, weights)
        if not selected:
            raise ValueError(
                f'cannot find the output layer in {float_path}: no MatMul with a weight leads to the logits through '
                'Gather and Add nodes alone'
            )
        # MatMul nodes keep their names through quantize_dynamic, which renames only Gemm nodes.
        nodes_to_quantize = [n.name for n in selected]
    if not selected:
        raise ValueError(f'{float_path} has no MatMul or Gemm with a weight to quantize')
    with tempfile.TemporaryDirectory() as directory:
        quantized_path = Path(directory) / path.name
        # quantize_dynamic first turns each Gemm into a MatMul and an Add with new names, so the linear layers are
        # selected by operator type, and the check below finds any that were lost on the way.
        quantize(
            float_path,
            quantized_path,
            op_types_to_quantize=['MatMul', 'Gemm'],
            nodes_to_quantize=nodes_to_quantize,
            per_channel=False,
            weight_type=quant_type.QInt8,
        )
        quantized = onnx.load(quantized_path)
    int8 = onnx.TensorProto.INT8
    made = sorted(sorted(t.dims) for t in quantized.graph.initializer if t.data_type == int8 and len(t.dims) == 2)
    # Sorted dimensions: a Gemm with transB=1 becomes a MatMul on the transposed matrix.
    expected = sorted(sorted(weights[n.input[1]]) for n in selected)
    integer_nodes = sum(n.op_type == 'MatMulInteger' for n in quantized.graph.node)
    if made != expected or integer_nodes != len(selected):
        raise ValueError(
            f'the quantizer made {integer_nodes} of the {len(selected)} selected matrices int8 (layers={layers!r}), '
            f'int8 shapes {made}, selected {expected}; no file was written'
        )
    props = {p.key: p.value for p in quantized.metadata_props} | {
        QUANTIZED_FROM_KEY: weights_sha256,
        QUANTIZED_FORMAT_KEY: str(ONNX_FORMAT),
    }
    onnx.helper.set_model_props(quantized, props)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f'{path.name}.partial')
    onnx.save(quantized, partial)
    os.replace(partial, path)


def _quantize_model(
    model_name_or_path: str,
    directory: Path,
    layers: QuantizedLayers,
    revision: str | None,
    token: str | bool | None,
    export: bool,
) -> Path:
    """Write the quantized graph of the model, a local directory or a Hub repository, under `directory` and return its
    path: from the model's `onnx/model.onnx`, or, when it has none or with `export`, from an export written under
    `directory` first.

    Raises:
        huggingface_hub.errors.LocalEntryNotFoundError: The Hub cannot be reached and `onnx/model.onnx` is not in the
            cache, so whether it exists is unknown.
    """
    float_file = f'{ONNX_DIR}/{ONNX_FILE_NAME}'
    float_path = None if export else _optional_file(model_name_or_path, float_file, revision, token)
    if float_path is None:
        weights_sha256 = _weights_sha256(model_name_or_path, revision, token)
        model = StaticLMForCausalLM.from_pretrained(model_name_or_path, revision=revision, token=token)
        float_path = _export(model, directory, weights_sha256)
    else:
        weights_sha256 = _check_export_config(model_name_or_path, float_file, revision, token).get('weights_sha256')
    path = directory / _quantized_file(layers)
    _quantize(float_path, path, layers, weights_sha256)
    return path


def export_dynamic_quantized_onnx_model(
    model_name_or_path: str,
    *,
    layers: QuantizedLayers = 'output',
    push_to_hub: bool = False,
    create_pr: bool = False,
) -> None:
    """Export a dynamically quantized int8 ONNX graph (`onnx/model_qint8_<layers>.onnx`) for a saved
    `StaticLMForCausalLM` checkpoint, exporting `onnx/model.onnx` first if absent.

    Applies ONNX Runtime per-tensor signed int8 dynamic quantization to the selected weight matrices while keeping
    embedding tables in float32. Load the saved graph via `StaticLMGenerator.from_pretrained(path, backend='onnx',
    model_kwargs={'quantize': layers})`. Because int8 quantization alters logits, evaluate cross-entropy on validation
    data before deployment (`staticlm eval --backend onnx --quantize <layers>`).

    Args:
        model_name_or_path (`str`):
            Local `save_pretrained` directory where the quantized graph is written, or (when `push_to_hub=True`) a
            Hugging Face Hub repository ID to upload into.
        layers (`Literal['output', 'linear']`, *optional*, defaults to `'output'`):
            Weight matrices to quantize to int8. `'output'` quantizes only the vocabulary output projection matrices;
            `'linear'` quantizes every linear projection across the input layer, backbone, and output head. RWKV-7
            (`mixer_body`) checkpoints support `'output'` only, writing `*_qint8_output.onnx` and
            `weights_qint8_output.bin`.
        push_to_hub (`bool`, *optional*, defaults to `False`):
            Upload the quantized files to `model_name_or_path` on Hugging Face Hub (along with `onnx/model.onnx` and
            `onnx/export_config.json` when the repository has no prior ONNX export).
        create_pr (`bool`, *optional*, defaults to `False`):
            Open a pull request on `model_name_or_path` when `push_to_hub=True`.

    Raises:
        ValueError: If `layers` is invalid; if `model_name_or_path` is not a local directory when `push_to_hub=False`,
            or `create_pr=True` without `push_to_hub=True`; if an existing `onnx/model.onnx` has a mismatched weight
            hash or format version; if the output projection nodes cannot be located or quantized; or if float ONNX
            export fails when `onnx/model.onnx` is missing.
        ImportError: If `onnx` or `onnxruntime` (or `onnxscript` when exporting float ONNX first) is not installed.
    """
    if layers not in get_args(QuantizedLayers):
        raise ValueError(f"layers must be 'output' or 'linear', not {layers!r}")
    # Imported here: staticlm.backend.recurrent_onnx imports this module.
    from staticlm.backend.recurrent_onnx import saved_is_recurrent, write_quantized

    def write(directory: Path) -> None:
        if saved_is_recurrent(model_name_or_path, None, None):
            write_quantized(model_name_or_path, directory, layers)
        else:
            _quantize_model(model_name_or_path, directory, layers, None, None, export=False)

    _write_or_push(
        model_name_or_path,
        push_to_hub,
        create_pr,
        write,
        f'Add the model exported to ONNX with int8 weights ({layers})',
    )
