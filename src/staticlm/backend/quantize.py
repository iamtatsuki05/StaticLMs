"""`export_dynamic_quantized_onnx_model`: the exported ONNX graph with int8 weights, for the `onnx` backend."""

import os
import tempfile
from pathlib import Path
from typing import Any, get_args

from huggingface_hub import HfApi
from huggingface_hub.errors import LocalEntryNotFoundError, RemoteEntryNotFoundError

from staticlm.backend.onnx import (
    _INSTALL,
    EXPORT_CONFIG_NAME,
    ONNX_DIR,
    ONNX_FILE_NAME,
    ONNX_FORMAT,
    QUANTIZED_FORMAT_KEY,
    QUANTIZED_FROM_KEY,
    WEIGHTS_NAME,
    QuantizedLayers,
    _check_export_config,
    _download,
    _export,
    _quantized_file,
    _sha256,
    export_onnx_model,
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
    float_path = None
    if not export:
        try:
            float_path = _download(model_name_or_path, float_file, revision, token)
        # First: LocalEntryNotFoundError is also a FileNotFoundError.
        except LocalEntryNotFoundError:
            raise
        except (FileNotFoundError, RemoteEntryNotFoundError):
            pass
    if float_path is None:
        weights_sha256 = _sha256(_download(model_name_or_path, WEIGHTS_NAME, revision, token))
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
    """Write `onnx/model_qint8_<layers>.onnx`, the exported graph of a saved `StaticLMForCausalLM` with the weights of
    some matrices in int8 (ONNX Runtime's dynamic quantization, signed int8 per tensor), exporting `onnx/model.onnx`
    first if it is missing. Load it with `StaticLMGenerator.from_pretrained(path, backend='onnx',
    model_kwargs={'quantize': layers})`, which makes the same graph in memory when the file is missing.

    The quantized graph does not give the greedy tokens of PyTorch; check its loss on your own data first (see
    docs/en/guides/generation.md).

    Args:
        model_name_or_path (`str`):
            A directory written by `save_pretrained`, where the file is written; or, with `push_to_hub`, a Hugging
            Face Hub repository id, to which it is uploaded.
        layers (`Literal['output', 'linear']`, *optional*, defaults to `'output'`):
            `'output'`: only the output layer's matrices, those whose products reach the scores through no other
            layer. `'linear'`: every linear layer: the input projection, the Transformer's and the output layer's.
            The embedding tables stay float32 in both.
        push_to_hub (`bool`, *optional*, defaults to `False`):
            Upload the file to the Hub repository `model_name_or_path`, with `onnx/model.onnx` and
            `onnx/export_config.json` when the repository has no ONNX export.
        create_pr (`bool`, *optional*, defaults to `False`):
            Upload as a pull request on the Hub repository.

    Raises:
        ValueError: `layers` is not `'output'` or `'linear'`; without `push_to_hub`, `model_name_or_path` is not a
            local directory, or `create_pr` is set; `onnx/model.onnx` was exported from other weights than the
            model's `model.safetensors`, or is of another graph format; its output layer is not found; the quantizer
            made other matrices int8 than those selected; or `onnx/model.onnx` is missing and `export_onnx_model`
            refuses the model.
        ImportError: onnx or onnxruntime is not installed, or, to export, onnxscript.
    """
    if layers not in get_args(QuantizedLayers):
        raise ValueError(f"layers must be 'output' or 'linear', not {layers!r}")
    float_file = f'{ONNX_DIR}/{ONNX_FILE_NAME}'
    if not push_to_hub:
        if create_pr:
            raise ValueError('create_pr needs push_to_hub=True')
        directory = Path(model_name_or_path)
        if not directory.is_dir():
            raise ValueError(
                f'{model_name_or_path!r} is not a local directory; to export a Hub model, pass push_to_hub=True'
            )
        if not (directory / float_file).is_file():
            export_onnx_model(model_name_or_path)
        weights_sha256 = _check_export_config(model_name_or_path, float_file, None, None).get('weights_sha256')
        _quantize(directory / float_file, directory / _quantized_file(layers), layers, weights_sha256)
        return
    with tempfile.TemporaryDirectory() as upload:
        _quantize_model(model_name_or_path, Path(upload), layers, None, None, export=False)
        HfApi().upload_folder(
            repo_id=model_name_or_path,
            folder_path=Path(upload) / ONNX_DIR,
            path_in_repo=ONNX_DIR,
            commit_message=f'Add the model exported to ONNX with int8 weights ({layers})',
            create_pr=create_pr,
        )
