"""The analyses of the scaling paper (P1) that need no training (review experiments E8 and E9), one saved run each.

    python -m staticlm_research.analyses latency RUN_DIR --validation_file DEV.parquet --train_blocks BLOCKS_000
    python -m staticlm_research.analyses tokens RUN_DIR --validation_file DEV.parquet --train_blocks BLOCKS_000

Each writes `RUN_DIR/analysis_<name>.json` (`{"analysis", "applies", "metrics", "conditions"}`), which
`staticlm_research.export` joins to the run's row as columns `<name>/<metric>`. An analysis that does not apply to the
run (`table` and the norm share of `tokens` on a model without a static table) writes `applies: false` and no metric,
so that one command runs on every cell of a grid. The analyses of the ONNX graphs stop with the export's error on a
body whose decode step the ONNX export does not write (the position and recurrent ablations).

The ONNX graphs (`GRAPHS`), each the decode step of `staticlm.export_onnx_model`: `fp32`; `int8_output` and
`int8_linear`, ONNX Runtime's dynamic quantization of the output layer or of every linear layer (signed int8 weights
per tensor; each call quantizes a linear layer's input with one scale computed from the whole input tensor, so a row's
scores depend on the other rows of its batch); `int8_static`, ONNX Runtime's static quantization of every linear layer
(QDQ: int8 weights per tensor, uint8 inputs whose scale and zero point are fixed by MinMax calibration on
`CALIBRATION_BLOCKS` training blocks, the first of `--train_blocks`, fed as prompts; the products' outputs stay float,
as the dynamic graphs' do). The embedding tables stay float32 in all. Every analysis of the graphs needs
`--train_blocks`.

The timed analyses run every graph in turn, the order reversed every round, a warm-up round and `REPS` timed rounds,
and report the median over rounds and the rounds' range over it (`_spread`), at 1 and 4 intra-op threads. `REPS` is
even, so that every graph takes each place in the order as often as the place opposite it.

- `latency` (E8): the decode step, one dev text of 512 tokens fed one token at a time from an empty cache, batch 1,
  the mean step time in each range of context lengths (`STEP_RANGES`). Per byte: the time per token divided by the dev
  texts' UTF-8 bytes per token (the original text, before the uncased tokenizer normalises it; special tokens not
  counted). Also each graph's file size.
- `prefill`: the time to the first token, one call that scores a prompt of `PROMPTS` tokens (the start of the same
  text) from an empty cache, the mean of `PROMPT_CALLS` calls in a row, beside the same prompt fed one token at a time
  (`stepwise`, the sum of the first steps of a decode pass of the same round). Tokenization and sampling are not
  timed.
- `throughput`: the decode step at batch `BATCHES` (one dev text of 512 tokens per row, all fed together), its time
  per step and the tokens per second it gives, `1000 * batch / ms`, by range of context.
- `memory`: the peak resident memory of a process that runs one graph with onnxruntime and numpy alone
  (`staticlm_research.ort_probe`, one intra-op thread): the peak so far after the imports, after opening the session
  and after decoding 512 positions at batch `MEMORY_BATCHES`; the bytes of the cache those positions fill, and of the
  graph's weights. The probe allocates the cache once for all positions; `OnnxBackend` grows it with copies.
- `profile` (E8): ONNX Runtime's profile of one decode pass after a warm-up pass, one thread, each graph: the
  milliseconds per step and the share of kernel time by operator type, and the share of the nodes that write a
  vocabulary-wide output (the output layer's products and bias; the quantization of its input is not counted).
- `int8`: on the first `QUALITY_BLOCKS` dev blocks, the cross-entropy of each graph, scored by feeding each block one
  position at a time at batch 1 as a single request decodes, its change from `fp32` with a 95% bootstrap interval over
  the blocks, and the cross-entropy of the model in PyTorch (`ce_torch`); `fp32` more than `FP32_TOLERANCE` from it is
  an error.
- `int8_suite`: the `training` downstream suite of `staticlm_research.downstream` (the subsets scored during
  training) scored through each graph at batch 1 and through PyTorch (`torch_...`). Needs the `downstream` extra.
- `table` (E8): the frozen static table stored in fp16 and in int8 (symmetric, one fp32 scale per row): the size of
  `model.safetensors` with the table so stored, and the change of dev cross-entropy when the model reads the table
  after that round trip, with a 95% bootstrap interval over the blocks.
- `tokens` (E8, E9): on the dev blocks, the share of `[UNK]` among the targets and the cross-entropy without them; the
  cross-entropy and the share of targets by frequency bucket (`RANK_EDGES`, ranks counted on the token block
  directory given, file 000 of the grid, which every budget starts with); and the share of the input vector's norm
  that comes from the static rows, `|P_E e| / (|P_E e| + |P_S s|)` for the parts of `e(x) = P [e; s] + b` (bias left
  out), over the input tokens and by their bucket.

The dev blocks are those `staticlm eval` scores in the grid: the first `DEV_BLOCKS` blocks of `BLOCK` tokens of the
validation file, with the special tokens around every text. Cross-entropy here is float32 on whatever device runs it,
so it differs from `eval.json` (bf16 on a GPU) by the precision; compare differences within one file.
"""

import argparse
import json
import os
import platform
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from collections import Counter
from collections.abc import Callable
from functools import partial
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.compute as pc
import torch
from datasets import Dataset
from safetensors.torch import load_file, save_file
from transformers import AutoTokenizer, PreTrainedTokenizerBase

import staticlm
from staticlm import StaticLMForCausalLM, export_dynamic_quantized_onnx_model, export_onnx_model
from staticlm.backend.onnx import ONNX_DIR, ONNX_FILE_NAME, OnnxBackend, QuantizedLayers
from staticlm.data import DataArguments, load_blocks, load_raw_dataset, read_token_blocks
from staticlm.evaluation import bootstrap_interval, token_cross_entropy
from staticlm.models.static_lm.modeling_static_lm import ProjectedInput
from staticlm_research import input_variants, ort_probe

BLOCK = 512
DEV_BLOCKS = 4033
"""The dev set of the grid: the first 4,033 blocks of 512 of `fineweb-007-first3000.parquet` (its 3,000 texts)."""
RANK_EDGES = (10, 100, 1000, 10000)
"""The frequency buckets: token ranks 1-10, 11-100, 101-1,000, 1,001-10,000 and the rest, ranked by the counts of the
training blocks (ties to the smaller id). Fixed so that every cell is cut the same way."""
STEP_RANGES = ((1, 65), (65, 273), (448, 511))
"""Context lengths whose decode steps are averaged, as in the earlier CPU jobs (`bench_step.py`)."""
THREADS = (1, 4)
REPS = 4
PROMPT_CALLS = 10
PROMPTS = (16, 64, 256, 511)
BATCHES = (1, 8, 32)
"""Batch sizes of `throughput`: one request, and the 8 and 32 requests a reviewer asked for."""
MEMORY_BATCHES = (1, 32)
CALIBRATION_BLOCKS = 32
CALIBRATION_BATCH = 4
QUALITY_BLOCKS = 512
FP32_TOLERANCE = 1e-3
SUITE_BATCH = 16
"""Rows per call of `int8_suite` in PyTorch, whose harness holds the scores of every position of a batch: 16 x 512 x
29,528 float32 is 0.97 GB. The graphs score one row at a time."""
DYNAMIC: dict[str, QuantizedLayers] = {'int8_output': 'output', 'int8_linear': 'linear'}
GRAPH_FILES = {
    'fp32': ONNX_FILE_NAME,
    'int8_output': 'model_qint8_output.onnx',
    'int8_linear': 'model_qint8_linear.onnx',
    'int8_static': 'model_qint8_static.onnx',
}
GRAPHS = tuple(GRAPH_FILES)
MULTITHREADED = ('latency', 'prefill', 'throughput')
GRAPH_ANALYSES = (*MULTITHREADED, 'profile', 'memory', 'int8', 'int8_suite')
ANALYSES = (*GRAPH_ANALYSES, 'table', 'tokens')
TABLE_KEY = 'model.static_table'
"""The frozen input table in a saved model's weights."""


# --- data -------------------------------------------------------------------------------------------------------


def dev_blocks(validation_file: str, tokenizer: PreTrainedTokenizerBase, count: int = DEV_BLOCKS) -> torch.Tensor:
    """`(N, BLOCK)` ids of the first `count` blocks of the file, cut as `staticlm eval` cuts them."""
    args = DataArguments(validation_file=validation_file, block_size=BLOCK)
    blocks = load_blocks(args, 'validation', tokenizer, BLOCK, count)
    assert isinstance(blocks, Dataset)  # cut from text
    return torch.tensor(list(blocks['input_ids']), dtype=torch.long)


def dev_texts(validation_file: str) -> list[str]:
    return list(load_raw_dataset(DataArguments(validation_file=validation_file), 'validation')['text'])


def bytes_per_token(texts: list[str], tokenizer: PreTrainedTokenizerBase) -> float:
    """UTF-8 bytes of the non-empty texts per token, special tokens not counted."""
    texts = [text for text in texts if text.strip()]
    ids = tokenizer(texts, add_special_tokens=False, return_attention_mask=False)['input_ids']
    return sum(len(text.encode()) for text in texts) / sum(map(len, ids))


def timing_ids(texts: list[str], tokenizer: PreTrainedTokenizerBase, rows: int = 1, length: int = BLOCK) -> np.ndarray:
    """`(rows, length)` ids: the starts of the first `rows` texts with `length` tokens or more (no special tokens)."""
    found = []
    for text in texts:
        ids = tokenizer(text, add_special_tokens=False)['input_ids']
        if len(ids) >= length:
            found.append(ids[:length])
            if len(found) == rows:
                return np.asarray(found, dtype=np.int64)
    raise ValueError(f'{len(found)} texts hold {length} tokens, fewer than {rows}')


def train_token_counts(directory: str, tokenizer: PreTrainedTokenizerBase) -> np.ndarray:
    """How often each token id occurs in a token block directory (all its blocks)."""
    blocks = read_token_blocks([directory], tokenizer, BLOCK, add_special_tokens=True, count=None)
    counts = np.zeros(len(tokenizer), dtype=np.int64)
    for batch in blocks.with_format('arrow').data.to_batches():
        ids = pc.list_flatten(batch.column('input_ids')).to_numpy()
        counts += np.bincount(ids, minlength=len(counts))
    return counts


def calibration_blocks(directory: str, tokenizer: PreTrainedTokenizerBase) -> np.ndarray:
    """`(CALIBRATION_BLOCKS, BLOCK)` ids: the first blocks of a token block directory."""
    blocks = read_token_blocks([directory], tokenizer, BLOCK, add_special_tokens=True, count=CALIBRATION_BLOCKS)
    if len(blocks) < CALIBRATION_BLOCKS:
        raise ValueError(f'{directory} holds {len(blocks)} blocks, fewer than the {CALIBRATION_BLOCKS} to calibrate')
    return np.asarray(list(blocks['input_ids']), dtype=np.int64)


# --- losses -----------------------------------------------------------------------------------------------------


@torch.no_grad()
def token_losses(model: StaticLMForCausalLM, blocks: torch.Tensor, batch_size: int = 16) -> torch.Tensor:
    """`(N, T - 1)` float32 cross-entropy of each next token of the blocks."""
    device = next(model.parameters()).device
    losses = []
    for batch in blocks.split(batch_size):
        batch = batch.to(device)
        logits = model(batch).logits
        assert logits is not None
        losses.append(token_cross_entropy(logits[:, :-1], batch[:, 1:]).cpu())
    return torch.cat(losses)


def onnx_token_losses(backend: OnnxBackend, blocks: torch.Tensor, batch_size: int = 1) -> torch.Tensor:
    """`(N, T - 1)` float32 cross-entropy of each next token of the blocks, the graph fed one position at a time."""
    losses = []
    for batch in blocks.split(batch_size):
        ids = batch.numpy()
        backend.reset()
        steps = []
        for t in range(ids.shape[1] - 1):
            scores = backend.logits(ids[:, t : t + 1], np.full((len(ids), 1), t, dtype=np.int64))
            steps.append(token_cross_entropy(torch.from_numpy(scores)[:, None], batch[:, t + 1 : t + 2]))
        losses.append(torch.cat(steps, dim=1))
    return torch.cat(losses)


def bucket_names(vocab_size: int) -> list[str]:
    """The names of the buckets of `rank_buckets`, by index; edges at or past the vocabulary's size cut nothing."""
    edges = (0, *(edge for edge in RANK_EDGES if edge < vocab_size), vocab_size)
    return [f'rank{low + 1}-{high}' for low, high in pairwise(edges)]


def rank_buckets(counts: np.ndarray) -> np.ndarray:
    """The bucket index of each token id (0 for the most frequent), by its rank in `counts`."""
    order = np.lexsort((np.arange(len(counts)), -counts))
    ranks = np.empty(len(counts), dtype=np.int64)
    ranks[order] = np.arange(len(counts))
    return np.searchsorted(RANK_EDGES, ranks, side='right')


def static_norm_share(model: StaticLMForCausalLM) -> torch.Tensor | None:
    """`(V,)` share of each token's input norm from the static rows, `|P_E e| / (|P_E e| + |P_S s|)`; `None` for an
    input layer without static rows."""
    layer = model.model.input_embedding
    if not isinstance(layer, ProjectedInput) or layer.rows is None:
        return None
    table = model.model.static_table if layer.rows_table is None else layer.rows_table
    assert table is not None
    with torch.no_grad():
        rows = torch.nn.functional.normalize(table, dim=-1) if layer.rows == 'unit' else table
        weight = layer.proj.weight.float()
        static = (rows.float() @ weight[:, : rows.shape[1]].T).norm(dim=-1)
        if layer.small is None:
            return torch.ones_like(static)
        learned = (layer.small.weight.float() @ weight[:, rows.shape[1] :].T).norm(dim=-1)
        return static / (static + learned)


def tokens_metrics(
    model: StaticLMForCausalLM, blocks: torch.Tensor, losses: torch.Tensor, counts: np.ndarray, unk_id: int
) -> dict[str, float]:
    targets = blocks[:, 1:]
    known = targets != unk_id
    metrics = {
        'ce': losses.mean().item(),
        'unk_share': 1 - known.float().mean().item(),
        'ce_without_unk': losses[known].mean().item(),
    }
    buckets = torch.from_numpy(rank_buckets(counts))
    names = bucket_names(len(counts))
    for index, name in enumerate(names):
        scored = buckets[targets] == index
        metrics[f'target_share_{name}'] = scored.float().mean().item()
        if scored.any():
            metrics[f'ce_{name}'] = losses[scored].mean().item()
    share = static_norm_share(model)
    if share is not None:
        metrics['static_norm_share'] = share[blocks].mean().item()
        for index, name in enumerate(names):
            read = buckets[blocks] == index
            if read.any():
                metrics[f'static_norm_share_{name}'] = share[blocks][read].mean().item()
    return metrics


def change_metrics(name: str, losses: torch.Tensor, reference: torch.Tensor) -> dict[str, float]:
    """`<name>`, `<name>_ci_low`, `<name>_ci_high`: the mean change of the loss from `reference`, with a 95% bootstrap
    interval over the blocks."""
    change = bootstrap_interval((losses - reference).mean(dim=1).double().numpy())
    return {name: change['mean'], f'{name}_ci_low': change['ci_low'], f'{name}_ci_high': change['ci_high']}


# --- the frozen table -------------------------------------------------------------------------------------------


def stored_table(table: torch.Tensor, kind: str) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    """The tensors that store `table` as `kind` (`fp16`, or `int8` with one fp32 scale per row), and the table the
    model reads back from them."""
    if kind == 'fp16':
        half = table.half()
        return {TABLE_KEY: half}, half.float()
    if kind == 'int8':
        scale = (table.abs().amax(dim=1, keepdim=True) / 127).clamp_min(torch.finfo(torch.float32).tiny)
        values = torch.round(table / scale).to(torch.int8)
        return {TABLE_KEY: values, f'{TABLE_KEY}_scale': scale[:, 0].contiguous()}, values.float() * scale
    raise ValueError(f'kind must be fp16 or int8, got {kind!r}')


def table_metrics(
    model: StaticLMForCausalLM, weights: Path, blocks: torch.Tensor, reference: torch.Tensor
) -> dict[str, float]:
    """File sizes and the loss change of the table stored as fp16 and int8; `reference` are the fp32 losses."""
    table = model.model.static_table
    assert table is not None
    saved = load_file(weights)
    if saved.get(TABLE_KEY, torch.empty(0)).dtype != torch.float32:
        raise ValueError(f'{weights} holds no float32 {TABLE_KEY} to store smaller')
    metrics = {'file_mb_fp32': weights.stat().st_size / 1e6, 'ce_fp32': reference.mean().item()}
    with tempfile.TemporaryDirectory() as directory:
        for kind in ('fp16', 'int8'):
            tensors, read_back = stored_table(table.cpu(), kind)
            path = Path(directory) / f'{kind}.safetensors'
            save_file({key: value for key, value in saved.items() if key != TABLE_KEY} | tensors, path)
            metrics[f'file_mb_{kind}'] = path.stat().st_size / 1e6
            original = table.clone()
            table.copy_(read_back)
            try:
                losses = token_losses(model, blocks)
            finally:
                table.copy_(original)
            metrics |= change_metrics(f'ce_change_{kind}', losses, reference)
    return metrics


# --- the ONNX graphs --------------------------------------------------------------------------------------------


def graph_file(directory: Path, graph: str) -> Path:
    return directory / ONNX_DIR / GRAPH_FILES[graph]


def quantize_static_graph(directory: Path, calibration: np.ndarray) -> None:
    """Write `int8_static` from `fp32`, calibrated on `calibration` fed as prompts of `CALIBRATION_BATCH` rows.

    Raises:
        ValueError: The quantizer made other matrices int8 than the graph's linear layers.
    """
    import onnx
    import onnxruntime as ort
    from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static

    float_path = graph_file(directory, 'fp32')
    graph = onnx.load(float_path).graph
    weights = {t.name for t in graph.initializer}
    linear = [n.name for n in graph.node if n.op_type in ('MatMul', 'Gemm') and n.input[1] in weights]
    session = ort.InferenceSession(str(float_path), providers=['CPUExecutionProvider'])
    feeds = iter(
        [ort_probe.prompt_feed(session, rows) for rows in np.split(calibration, len(calibration) // CALIBRATION_BATCH)]
    )

    class Prompts(CalibrationDataReader):  # type: ignore[misc]
        def get_next(self) -> dict[str, np.ndarray] | None:
            return next(feeds, None)

    path = graph_file(directory, 'int8_static')
    quantize_static(
        float_path,
        path,
        Prompts(),
        quant_format=QuantFormat.QDQ,
        op_types_to_quantize=['MatMul', 'Gemm'],
        nodes_to_quantize=linear,
        per_channel=False,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        extra_options={'OpTypesToExcludeOutputQuantization': ['MatMul', 'Gemm']},
    )
    int8 = onnx.TensorProto.INT8
    made = sum(t.data_type == int8 and len(t.dims) == 2 for t in onnx.load(path).graph.initializer)
    if made != len(linear):
        raise ValueError(f'static quantization made {made} matrices int8, not the {len(linear)} linear layers')


def export_graphs(
    run_dir: Path, directory: Path, graphs: tuple[str, ...] = GRAPHS, calibration: np.ndarray | None = None
) -> None:
    """Export the run's model to ONNX as each of `graphs` in `directory`, so that the run directory is only read;
    `int8_static` needs `calibration`.

    Raises:
        ValueError: `graphs` names `int8_static` and no `calibration` is given.
    """
    if 'int8_static' in graphs and calibration is None:
        raise ValueError('int8_static needs calibration blocks')
    for path in run_dir.iterdir():
        if path.suffix == '.json' or path.name == 'model.safetensors':
            shutil.copy(path, directory)
    export_onnx_model(str(directory))
    for graph, layers in DYNAMIC.items():
        if graph in graphs:
            export_dynamic_quantized_onnx_model(str(directory), layers=layers)
    if calibration is not None and 'int8_static' in graphs:
        quantize_static_graph(directory, calibration)


def open_backend(directory: Path, graph: str, threads: int = 1, options: Any = None) -> OnnxBackend:
    """A backend on the graph, with `threads` intra-op threads unless `options` (`onnxruntime.SessionOptions`)."""
    import onnxruntime as ort

    if options is None:
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
    path = str(graph_file(directory, graph))
    return OnnxBackend(ort.InferenceSession(path, options, providers=['CPUExecutionProvider']))


def weights_mb(path: Path) -> float:
    """The bytes of the graph's initializers (its weights and constants)."""
    import onnx
    from onnx import numpy_helper

    return sum(numpy_helper.to_array(t).nbytes for t in onnx.load(path).graph.initializer) / 1e6


# --- timing -----------------------------------------------------------------------------------------------------


def checked(scores: np.ndarray) -> np.ndarray:
    if not np.isfinite(scores).all():
        raise ValueError('the graph gave a score that is not finite')
    return scores


def decode_pass(backend: OnnxBackend, ids: np.ndarray) -> list[float]:
    """Step times in seconds of `ids` `(B, T)` fed one position at a time from an empty cache (`T - 1` steps)."""
    backend.reset()
    times = []
    for t in range(ids.shape[1] - 1):
        start = time.perf_counter()
        scores = backend.logits(ids[:, t : t + 1], np.full((len(ids), 1), t, dtype=np.int64))
        times.append(time.perf_counter() - start)
    checked(scores)
    return times


def prefill_round(backend: OnnxBackend, ids: np.ndarray) -> dict[str, float]:
    """One round of `prefill`: a decode pass over `ids` `(1, T)`, then `PROMPT_CALLS` calls on each of `PROMPTS`; the
    milliseconds of the first steps of the pass (`stepwise<P>`) and of one call (`ttft<P>`)."""
    times = decode_pass(backend, ids)
    result = {f'stepwise{prompt}': 1000 * sum(times[:prompt]) for prompt in PROMPTS}
    for prompt in PROMPTS:
        positions = np.arange(prompt, dtype=np.int64)[None]
        start = time.perf_counter()
        for _ in range(PROMPT_CALLS):
            backend.reset()
            scores = backend.logits(ids[:, :prompt], positions)
        result[f'ttft{prompt}'] = 1000 * (time.perf_counter() - start) / PROMPT_CALLS
        checked(scores)
    return result


def alternate[T](
    backends: dict[str, OnnxBackend], measure: Callable[[OnnxBackend], T], reps: int
) -> dict[str, list[T]]:
    """`reps` measurements of each backend after a warm-up round, the backends in turn and their order reversed every
    round, so that a drift of the machine falls on all of them alike."""
    results: dict[str, list[T]] = {name: [] for name in backends}
    names = list(backends)
    for round_ in range(reps + 1):
        for name in names if round_ % 2 == 0 else names[::-1]:
            value = measure(backends[name])
            if round_:
                results[name].append(value)
    return results


def range_medians(passes: list[list[float]]) -> dict[str, tuple[float, float]]:
    """For each of `STEP_RANGES`, labelled `ctx<first>-<last>` (the step at index `t` reads a context of `t` tokens):
    the median over passes of the mean step time in milliseconds, and the passes' range over that median."""
    medians = {}
    for low, high in STEP_RANGES:
        per_pass = [1000 * statistics.fmean(times[low:high]) for times in passes]
        medians[f'ctx{low}-{high - 1}'] = median_spread(per_pass)
    return medians


def median_spread(values: list[float]) -> tuple[float, float]:
    median = statistics.median(values)
    return median, (max(values) - min(values)) / median


def latency_metrics(directory: Path, ids: np.ndarray, per_token_bytes: float) -> dict[str, float]:
    metrics = {'bytes_per_token': per_token_bytes}
    for graph in GRAPHS:
        metrics[f'{graph}_file_mb'] = graph_file(directory, graph).stat().st_size / 1e6
    for threads in THREADS:
        backends = {graph: open_backend(directory, graph, threads) for graph in GRAPHS}
        for graph, passes in alternate(backends, partial(decode_pass, ids=ids), REPS).items():
            for label, (median, spread) in range_medians(passes).items():
                key = f'{graph}_t{threads}_{label}'
                metrics[f'{key}_ms_per_token'] = median
                metrics[f'{key}_ms_per_byte'] = median / per_token_bytes
                metrics[f'{key}_spread'] = spread
    return metrics


def prefill_metrics(directory: Path, ids: np.ndarray) -> dict[str, float]:
    metrics = {}
    for threads in THREADS:
        backends = {graph: open_backend(directory, graph, threads) for graph in GRAPHS}
        for graph, rounds in alternate(backends, partial(prefill_round, ids=ids), REPS).items():
            for prompt in PROMPTS:
                key = f'{graph}_t{threads}_p{prompt}'
                ttft, spread = median_spread([result[f'ttft{prompt}'] for result in rounds])
                metrics[f'{key}_ttft_ms'] = ttft
                metrics[f'{key}_spread'] = spread
                metrics[f'{key}_stepwise_ms'] = statistics.median(result[f'stepwise{prompt}'] for result in rounds)
    return metrics


def throughput_metrics(directory: Path, ids: np.ndarray) -> dict[str, float]:
    metrics = {}
    for threads in THREADS:
        backends = {graph: open_backend(directory, graph, threads) for graph in GRAPHS}
        for batch in BATCHES:
            for graph, passes in alternate(backends, partial(decode_pass, ids=ids[:batch]), REPS).items():
                for label, (median, spread) in range_medians(passes).items():
                    key = f'{graph}_t{threads}_b{batch}_{label}'
                    metrics[f'{key}_ms_per_step'] = median
                    metrics[f'{key}_tokens_per_s'] = 1000 * batch / median
                    metrics[f'{key}_spread'] = spread
    return metrics


def memory_metrics(directory: Path, ids: np.ndarray) -> dict[str, float]:
    """Each graph's weights, and what `ort_probe` measures for it in a process of its own at each batch."""
    metrics = {f'{graph}_weights_mb': weights_mb(graph_file(directory, graph)) for graph in GRAPHS}
    with tempfile.TemporaryDirectory() as scratch:
        for batch in MEMORY_BATCHES:
            rows = Path(scratch) / f'ids_{batch}.npy'
            np.save(rows, ids[:batch])
            for graph in GRAPHS:
                command = [sys.executable, '-P', ort_probe.__file__, str(graph_file(directory, graph)), str(rows)]
                out = subprocess.run(command, check=True, capture_output=True, text=True).stdout
                probe = json.loads(out.splitlines()[-1])
                metrics |= {f'{graph}_b{batch}_{name}': value for name, value in probe.items()}
    return metrics


def profile_metrics(directory: Path, ids: np.ndarray, vocab_size: int) -> dict[str, float]:
    """Kernel time by operator type in one thread over one pass after a warm-up pass, from ONNX Runtime's profile."""
    import onnxruntime as ort

    metrics: dict[str, float] = {}
    for graph in GRAPHS:
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.enable_profiling = True
        options.profile_file_prefix = str(directory / f'profile_{graph}')
        backend = open_backend(directory, graph, options=options)
        for _ in range(2):
            decode_pass(backend, ids)
        events = json.loads(Path(backend.session.end_profiling()).read_text())
        metrics |= {f'{graph}_{key}': value for key, value in profile_shares(events, ids.shape[1] - 1, vocab_size)}
    return metrics


def profile_shares(events: list[dict[str, Any]], steps: int, vocab_size: int) -> list[tuple[str, float]]:
    """From the events of ONNX Runtime's profile: the mean wall time of the last `steps` runs, their mean kernel time,
    the share of kernel time of the nodes whose output is `vocab_size` wide, and the milliseconds per run and the share
    of kernel time of each operator type."""
    runs = sorted((e for e in events if e.get('name') == 'model_run'), key=lambda e: e['ts'])[-steps:]
    if len(runs) < steps:
        raise ValueError(f'the profile holds {len(runs)} runs, fewer than the {steps} steps of a pass')
    start = runs[0]['ts']
    nodes = [e for e in events if e.get('cat') == 'Node' and e['name'].endswith('_kernel_time') and e['ts'] >= start]
    by_op: Counter[str] = Counter()
    vocabulary = 0.0
    for node in nodes:
        by_op[node['args']['op_name']] += node['dur']
        shapes = [shape for output in node['args'].get('output_type_shape', []) for shape in output.values()]
        vocabulary += node['dur'] * any(shape and shape[-1] == vocab_size for shape in shapes)
    total = sum(by_op.values())
    return [
        ('step_ms', statistics.fmean(run['dur'] for run in runs) / 1000),
        ('kernel_ms', total / steps / 1000),
        ('output_layer_share', vocabulary / total),
        *((f'share_{op}', time / total) for op, time in by_op.most_common()),
        *((f'ms_{op}', time / steps / 1000) for op, time in by_op.most_common()),
    ]


# --- quality of the int8 graphs ---------------------------------------------------------------------------------


def int8_metrics(directory: Path, model: StaticLMForCausalLM, blocks: torch.Tensor, threads: int) -> dict[str, float]:
    reference = token_losses(model, blocks)
    metrics = {'ce_torch': reference.mean().item()}
    losses = {graph: onnx_token_losses(open_backend(directory, graph, threads), blocks) for graph in GRAPHS}
    if not abs(losses['fp32'].mean().item() - metrics['ce_torch']) <= FP32_TOLERANCE:
        raise ValueError(f'the fp32 graph scores {losses["fp32"].mean().item()}, PyTorch {metrics["ce_torch"]}')
    for graph, graph_losses in losses.items():
        metrics[f'{graph}_ce'] = graph_losses.mean().item()
        metrics[f'{graph}_file_mb'] = graph_file(directory, graph).stat().st_size / 1e6
        if graph != 'fp32':
            metrics |= change_metrics(f'{graph}_ce_change', graph_losses, losses['fp32'])
    return metrics


def int8_suite_metrics(
    directory: Path, model: StaticLMForCausalLM, tokenizer: PreTrainedTokenizerBase, threads: int
) -> dict[str, float]:
    from staticlm_research import downstream

    specs = downstream.SUITES['training']
    harnesses = {'torch': downstream.StaticLMHarnessModel(model, tokenizer, SUITE_BATCH)}
    for graph in GRAPHS:
        backend = open_backend(directory, graph, threads)
        harnesses[graph] = downstream.OnnxHarnessModel(model, tokenizer, 1, backend)
    metrics: dict[str, float] = {}
    for name, harness in harnesses.items():
        for spec, scores in downstream.evaluate_harness(harness, specs).items():
            metrics |= {f'{name}_{spec}/{metric}': value for metric, value in scores.items() if metric != 'seconds'}
    return metrics


# --- the command ------------------------------------------------------------------------------------------------


def cpu_conditions() -> dict[str, Any]:
    usable = len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else os.cpu_count()
    model = platform.processor()
    cpuinfo = Path('/proc/cpuinfo')
    if cpuinfo.is_file():
        model = next((line.split(':', 1)[1].strip() for line in cpuinfo.read_text().splitlines()
                      if line.startswith('model name')), model)  # fmt: skip
    return {'cpu': model, 'usable_cpus': usable, 'load_start': os.getloadavg()[0]}


def graph_conditions(analysis: str) -> dict[str, Any]:
    """What an analysis of the graphs records of its protocol, besides the machine."""
    timed: dict[str, Any] = {'threads': list(THREADS), 'reps': REPS, 'order': 'graphs in turn, reversed every round'}
    ranges: dict[str, Any] = {'step_ranges': [f'{low}-{high - 1}' for low, high in STEP_RANGES]}
    protocols: dict[str, dict[str, Any]] = {
        'latency': timed | ranges | {'batch': 1, 'tokens_fed': BLOCK - 1},
        'prefill': timed | {'batch': 1, 'prompts': list(PROMPTS), 'calls_per_prompt': PROMPT_CALLS},
        'throughput': timed | ranges | {'batches': list(BATCHES), 'tokens_fed': BLOCK - 1},
        'memory': {'threads': [1], 'batches': list(MEMORY_BATCHES), 'positions': BLOCK},
        'profile': {'threads': [1], 'reps': 1, 'batch': 1, 'tokens_fed': BLOCK - 1},
        'int8': {'batch': 1, 'dev_blocks': QUALITY_BLOCKS},
        'int8_suite': {'suite': 'training', 'batch': 1, 'torch_batch': SUITE_BATCH},
    }
    return protocols[analysis]


def run_graphs(
    analysis: str, run_dir: Path, validation_file: str, train_blocks: str, tokenizer: PreTrainedTokenizerBase
) -> tuple[dict[str, float], dict[str, Any]]:
    """The metrics and conditions of an analysis of the ONNX graphs."""
    import onnxruntime as ort

    usable = cpu_conditions()['usable_cpus']
    if analysis in MULTITHREADED and usable < max(THREADS):
        raise ValueError(f'{analysis} times {max(THREADS)} threads, but the process may use {usable} CPUs')
    conditions = graph_conditions(analysis) | {
        'onnxruntime_version': ort.__version__,
        'graphs': list(GRAPHS),
        'calibration': f'int8_static: the first {CALIBRATION_BLOCKS} blocks of {Path(train_blocks).name}, MinMax',
    }
    with tempfile.TemporaryDirectory() as scratch:
        directory = Path(scratch)
        export_graphs(run_dir, directory, calibration=calibration_blocks(train_blocks, tokenizer))
        if analysis in ('int8', 'int8_suite'):
            model = StaticLMForCausalLM.from_pretrained(run_dir).float().eval()
            conditions['intra_op_threads'] = usable
            if analysis == 'int8_suite':
                return int8_suite_metrics(directory, model, tokenizer, usable), conditions
            blocks = dev_blocks(validation_file, tokenizer, QUALITY_BLOCKS)
            return int8_metrics(directory, model, blocks, usable), conditions
        texts = dev_texts(validation_file)
        rows = {'throughput': max(BATCHES), 'memory': max(MEMORY_BATCHES)}.get(analysis, 1)
        ids = timing_ids(texts, tokenizer, rows)
        vocab_size = json.loads((run_dir / 'config.json').read_text())['vocab_size']
        measures: dict[str, Callable[[], dict[str, float]]] = {
            'latency': lambda: latency_metrics(directory, ids, bytes_per_token(texts, tokenizer)),
            'prefill': lambda: prefill_metrics(directory, ids),
            'throughput': lambda: throughput_metrics(directory, ids),
            'memory': lambda: memory_metrics(directory, ids),
            'profile': lambda: profile_metrics(directory, ids, vocab_size),
        }
        return measures[analysis](), conditions


def run(analysis: str, run_dir: Path, validation_file: str, train_blocks: str | None) -> dict[str, Any]:
    """Run one analysis on a saved model and return what `main` writes."""
    started = time.time()
    conditions: dict[str, Any] = {
        'model': run_dir.name,
        'validation_file': Path(validation_file).name,
        'staticlm_version': staticlm.__version__,
        'torch_version': torch.__version__,
        'torch_threads': torch.get_num_threads(),
        **cpu_conditions(),
    }
    tokenizer = AutoTokenizer.from_pretrained(run_dir)
    metrics: dict[str, float] = {}
    applies = True
    if analysis in GRAPH_ANALYSES:
        if train_blocks is None:
            raise ValueError(f'{analysis} needs --train_blocks, whose first blocks calibrate the int8_static graph')
        metrics, graph_run = run_graphs(analysis, run_dir, validation_file, train_blocks, tokenizer)
        conditions |= graph_run
    else:
        model = StaticLMForCausalLM.from_pretrained(run_dir).float().eval()
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model.to(device)
        conditions['device'] = device.type
        if analysis == 'table' and model.model.static_table is None:
            applies = False
        else:
            blocks = dev_blocks(validation_file, tokenizer)
            conditions['dev_blocks'] = len(blocks)
            losses = token_losses(model, blocks)
            if analysis == 'table':
                conditions |= {'int8': 'symmetric, one fp32 scale per row', 'bootstrap_samples': 1000}
                metrics = table_metrics(model, run_dir / 'model.safetensors', blocks, losses)
            else:
                if train_blocks is None:
                    raise ValueError('tokens needs --train_blocks, the token block directory the buckets count')
                counts = train_token_counts(train_blocks, tokenizer)
                conditions |= {'train_blocks': Path(train_blocks).name, 'train_tokens': int(counts.sum())}
                conditions['rank_edges'] = list(RANK_EDGES)
                assert tokenizer.unk_token_id is not None
                metrics = tokens_metrics(model, blocks, losses, counts, tokenizer.unk_token_id)
    conditions |= {'load_end': os.getloadavg()[0], 'seconds': time.time() - started}
    return {'analysis': analysis, 'applies': applies, 'metrics': metrics, 'conditions': conditions}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('analysis', choices=ANALYSES)
    parser.add_argument('run_dir', type=Path, help='A saved StaticLMForCausalLM (a run directory of the run root).')
    parser.add_argument('--validation_file', required=True, help='The dev texts (fineweb-007-first3000.parquet).')
    parser.add_argument(
        '--train_blocks', help='tokens, and the analyses of the graphs: the token block directory (fineweb_000).'
    )
    parser.add_argument('--output_file', type=Path, help='Default: RUN_DIR/analysis_<analysis>.json.')
    args = parser.parse_args(argv)
    input_variants.register()
    result = run(args.analysis, args.run_dir, args.validation_file, args.train_blocks)
    path = args.output_file or args.run_dir / f'analysis_{args.analysis}.json'
    partial_path = path.with_name(f'{path.name}.partial')
    partial_path.write_text(json.dumps(result, indent=2) + '\n')
    os.replace(partial_path, path)
    print(json.dumps(result['metrics'], indent=1))


if __name__ == '__main__':
    main()
