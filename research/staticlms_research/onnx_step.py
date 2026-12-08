"""Shared ONNX step export, quantization, session, validation, and evaluation-block utilities for research tools."""

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from transformers import PreTrainedTokenizerBase

from staticlms_research.step_time import session_options

BLOCK = 512
RANGES: dict[str, tuple[int, int]] = {
    'ctx1-64': (1, 65),
    'ctx65-272': (65, 273),
    'ctx448-510': (448, 511),
    'ctx1-510': (1, 511),
}


def dev_blocks(
    tokenizer: PreTrainedTokenizerBase, texts: Sequence[str | None], count: int, block_size: int = BLOCK
) -> np.ndarray:
    """`(count, block_size)` int64 token ids cut from non-empty `texts` in 1,000-text batches with special tokens,
    matching `staticlms eval` (`group_texts`)."""
    if count < 1:
        raise ValueError(f'count must be positive, got {count}')
    if any(t is not None and not isinstance(t, str) for t in texts):
        raise ValueError('texts must hold strings')
    non_empty = [t for t in texts if isinstance(t, str) and t.strip()]
    if not non_empty:
        raise ValueError(f'the data has only 0 blocks of {block_size}')
    ids = tokenizer(non_empty, add_special_tokens=True, return_attention_mask=False)['input_ids']
    blocks: list[np.ndarray] = []
    for start in range(0, len(ids), 1000):
        tokens = np.concatenate([np.asarray(row, dtype=np.int64) for row in ids[start : start + 1000]])
        blocks += list(tokens[: len(tokens) // block_size * block_size].reshape(-1, block_size))
        if len(blocks) >= count:
            return np.stack(blocks[:count])
    raise ValueError(f'the data has only {len(blocks)} blocks of {block_size}')


def quantize_output_onnx(float_path: Path, path: Path, vocab_size: int) -> tuple[str, tuple[int, ...]]:
    """Dynamically quantize the single output MatMul or Gemm node whose weight has `vocab_size` columns to QInt8.

    Returns:
        `(node_name, weight_dims)` of the quantized output matrix.
    """
    import onnx
    from onnxruntime.quantization import QuantType, quantize_dynamic

    graph = onnx.load(str(float_path)).graph
    weights = {t.name: tuple(t.dims) for t in graph.initializer}
    output = [
        n.name for n in graph.node if n.op_type in ('MatMul', 'Gemm') and vocab_size in weights.get(n.input[1], ())
    ]
    if len(output) != 1:
        raise ValueError(f'expected one output matrix of {vocab_size} columns, found nodes {output}')
    quantize_dynamic(
        float_path,
        path,
        op_types_to_quantize=['MatMul', 'Gemm'],
        nodes_to_quantize=output,
        per_channel=False,
        weight_type=QuantType.QInt8,
    )
    quantized = onnx.load(str(path)).graph
    int8 = [tuple(t.dims) for t in quantized.initializer if t.data_type == onnx.TensorProto.INT8 and len(t.dims) == 2]
    if len(int8) != 1 or vocab_size not in int8[0]:
        raise ValueError(f'the quantizer made these matrices int8: {int8}')
    return str(output[0]), int8[0]


def ort_session(path: Path | str, threads: int = 1, spinning: bool = True, options: Any = None) -> Any:
    """Open a CPU `onnxruntime.InferenceSession` on `path` with `step_time.session_options(threads, spinning)` when
    `options` is not supplied."""
    import onnxruntime as ort

    if options is None:
        options = session_options(threads, spinning=spinning)
    return ort.InferenceSession(str(path), options, providers=['CPUExecutionProvider'])


def node_count(path: Path | str) -> int:
    """Count operator nodes in the ONNX graph at `path`."""
    import onnx

    return len(onnx.load(str(path)).graph.node)


def check_finite_scores(scores: np.ndarray) -> np.ndarray:
    """Raise `ValueError` if any value in `scores` is not finite; otherwise return `scores`."""
    if not np.isfinite(scores).all():
        raise ValueError('the graph gave a score that is not finite')
    return scores
