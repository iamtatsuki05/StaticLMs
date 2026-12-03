"""The analyses of the scaling paper (P1) that need no training (review experiments E8 and E9), one saved run each.

    python -m staticlm_research.analyses latency RUN_DIR --validation_file DEV.parquet
    python -m staticlm_research.analyses profile RUN_DIR --validation_file DEV.parquet
    python -m staticlm_research.analyses table RUN_DIR --validation_file DEV.parquet
    python -m staticlm_research.analyses tokens RUN_DIR --validation_file DEV.parquet --train_blocks BLOCKS_000

Each writes `RUN_DIR/analysis_<name>.json` (`{"analysis", "applies", "metrics", "conditions"}`), which
`staticlm_research.export` joins to the run's row as columns `<name>/<metric>`. An analysis that does not apply to the
run (`table` and the norm share of `tokens` on a model without a static table) writes `applies: false` and no metric,
so that one command runs on every cell of a grid. `latency` and `profile` stop with the export's error on a body
whose decode step the ONNX export does not write (the position and recurrent ablations).

- `latency` (E8): the CPU decode step in ONNX Runtime, timed as the earlier CPU jobs timed it: one dev text of 512
  tokens fed one token at a time from an empty cache, batch 1, a warm-up pass and `REPS` timed passes, the median over
  passes of the mean step time in each range of context lengths (`STEP_RANGES`), with 1 and 4 threads, for the fp32
  graph, the output layer in int8 and every linear layer in int8 (`GRAPHS`). Per byte: the time per token divided by
  the dev texts' UTF-8 bytes per token (the original text, before the uncased tokenizer normalises it; special
  tokens not counted). Also each graph's file size.
- `profile` (E8): ONNX Runtime's profile of the same timed pass, one thread, fp32 and int8 output layer: the share of
  kernel time by operator type, and of the nodes that write a vocabulary-wide output (the output layer's products
  and bias; the quantization of its input is not counted).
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
import tempfile
import time
from collections import Counter
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.compute as pc
import torch
from safetensors.torch import load_file, save_file
from transformers import AutoTokenizer, PreTrainedTokenizerBase

import staticlm
from staticlm import StaticLMForCausalLM, StaticLMGenerator, export_dynamic_quantized_onnx_model, export_onnx_model
from staticlm.backend.onnx import ONNX_DIR, ONNX_FILE_NAME, OnnxBackend, QuantizedLayers
from staticlm.data import DataArguments, load_blocks, load_raw_dataset, read_token_blocks
from staticlm.evaluation import bootstrap_interval, token_cross_entropy
from staticlm.models.static_lm.modeling_static_lm import ProjectedInput
from staticlm_research import input_variants

BLOCK = 512
DEV_BLOCKS = 4033
"""The dev set of the grid: the first 4,033 blocks of 512 of `fineweb-007-first3000.parquet` (its 3,000 texts)."""
RANK_EDGES = (10, 100, 1000, 10000)
"""The frequency buckets: token ranks 1-10, 11-100, 101-1,000, 1,001-10,000 and the rest, ranked by the counts of the
training blocks (ties to the smaller id). Fixed so that every cell is cut the same way."""
STEP_RANGES = ((1, 65), (65, 273), (448, 511))
"""Context lengths whose decode steps are averaged, as in the earlier CPU jobs (`bench_step.py`)."""
THREADS = (1, 4)
REPS = 3
GRAPHS: dict[str, QuantizedLayers | None] = {'fp32': None, 'int8_output': 'output', 'int8_linear': 'linear'}
PROFILED = ('fp32', 'int8_output')
ANALYSES = ('latency', 'profile', 'table', 'tokens')
TABLE_KEY = 'model.static_table'
"""The frozen input table in a saved model's weights."""


# --- data -------------------------------------------------------------------------------------------------------


def dev_blocks(validation_file: str, tokenizer: PreTrainedTokenizerBase, count: int = DEV_BLOCKS) -> torch.Tensor:
    """`(N, BLOCK)` ids of the first `count` blocks of the file, cut as `staticlm eval` cuts them."""
    args = DataArguments(validation_file=validation_file, block_size=BLOCK)
    blocks = load_blocks(args, 'validation', tokenizer, BLOCK, count)
    return torch.tensor(list(blocks['input_ids']), dtype=torch.long)


def dev_texts(validation_file: str) -> list[str]:
    return list(load_raw_dataset(DataArguments(validation_file=validation_file), 'validation')['text'])


def bytes_per_token(texts: list[str], tokenizer: PreTrainedTokenizerBase) -> float:
    """UTF-8 bytes of the non-empty texts per token, special tokens not counted."""
    texts = [text for text in texts if text.strip()]
    ids = tokenizer(texts, add_special_tokens=False, return_attention_mask=False)['input_ids']
    return sum(len(text.encode()) for text in texts) / sum(map(len, ids))


def timing_text(texts: list[str], tokenizer: PreTrainedTokenizerBase, length: int = BLOCK) -> np.ndarray:
    """`(1, length)` ids: the start of the first text with `length` tokens or more (no special tokens)."""
    for text in texts:
        ids = tokenizer(text, add_special_tokens=False)['input_ids']
        if len(ids) >= length:
            return np.asarray([ids[:length]], dtype=np.int64)
    raise ValueError(f'no text holds {length} tokens')


def train_token_counts(directory: str, tokenizer: PreTrainedTokenizerBase) -> np.ndarray:
    """How often each token id occurs in a token block directory (all its blocks)."""
    blocks = read_token_blocks([directory], tokenizer, BLOCK, add_special_tokens=True, count=None)
    counts = np.zeros(len(tokenizer), dtype=np.int64)
    for batch in blocks.with_format('arrow').data.to_batches():
        ids = pc.list_flatten(batch.column('input_ids')).to_numpy()
        counts += np.bincount(ids, minlength=len(counts))
    return counts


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
            change = bootstrap_interval((losses - reference).mean(dim=1).double().numpy())
            metrics |= {
                f'ce_change_{kind}': change['mean'],
                f'ce_change_{kind}_ci_low': change['ci_low'],
                f'ce_change_{kind}_ci_high': change['ci_high'],
            }
    return metrics


# --- the CPU decode step ----------------------------------------------------------------------------------------


def export_graphs(run_dir: Path, directory: Path) -> None:
    """Export the run's model to ONNX with each of `GRAPHS` in `directory`, so that the run directory is only read."""
    for path in run_dir.iterdir():
        if path.suffix == '.json' or path.name == 'model.safetensors':
            shutil.copy(path, directory)
    export_onnx_model(str(directory))
    for layers in GRAPHS.values():
        if layers is not None:
            export_dynamic_quantized_onnx_model(str(directory), layers=layers)


def graph_file(directory: Path, layers: QuantizedLayers | None) -> Path:
    name = ONNX_FILE_NAME if layers is None else f'model_qint8_{layers}.onnx'
    return directory / ONNX_DIR / name


def timed_passes(backend: OnnxBackend, ids: np.ndarray, reps: int) -> list[list[float]]:
    """Step times in seconds of `reps` passes over `ids`, after one warm-up pass."""
    passes = []
    for _ in range(reps + 1):
        backend.reset()
        times = []
        for t in range(ids.shape[1] - 1):
            start = time.perf_counter()
            scores = backend.logits(ids[:, t : t + 1], np.full((1, 1), t, dtype=np.int64))
            times.append(time.perf_counter() - start)
        if not np.isfinite(scores).all():
            raise ValueError('the graph gave a score that is not finite')
        passes.append(times)
    return passes[1:]


def latency_metrics(directory: Path, ids: np.ndarray, per_token_bytes: float, reps: int = REPS) -> dict[str, float]:
    metrics = {'bytes_per_token': per_token_bytes}
    for graph, layers in GRAPHS.items():
        metrics[f'{graph}_file_mb'] = graph_file(directory, layers).stat().st_size / 1e6
        for threads in THREADS:
            generator = StaticLMGenerator.from_pretrained(
                str(directory), backend='onnx', model_kwargs={'num_threads': threads, 'quantize': layers}
            )
            assert isinstance(generator.backend, OnnxBackend)
            passes = timed_passes(generator.backend, ids, reps)
            for label, (median, spread) in range_medians(passes).items():
                key = f'{graph}_t{threads}_{label}'
                metrics[f'{key}_ms_per_token'] = median
                metrics[f'{key}_ms_per_byte'] = median / per_token_bytes
                metrics[f'{key}_spread'] = spread
    return metrics


def range_medians(passes: list[list[float]]) -> dict[str, tuple[float, float]]:
    """For each of `STEP_RANGES`, labelled `ctx<first>-<last>` (the step at index `t` reads a context of `t` tokens):
    the median over passes of the mean step time in milliseconds, and the passes' range over that median."""
    medians = {}
    for low, high in STEP_RANGES:
        per_pass = [1000 * statistics.fmean(times[low:high]) for times in passes]
        median = statistics.median(per_pass)
        medians[f'ctx{low}-{high - 1}'] = (median, (max(per_pass) - min(per_pass)) / median)
    return medians


def profile_metrics(directory: Path, ids: np.ndarray, vocab_size: int) -> dict[str, float]:
    """Kernel time by operator type in one thread over one pass after a warm-up pass, from ONNX Runtime's profile."""
    import onnxruntime as ort

    metrics: dict[str, float] = {}
    for graph in PROFILED:
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.enable_profiling = True
        options.profile_file_prefix = str(directory / f'profile_{graph}')
        generator = StaticLMGenerator.from_pretrained(
            str(directory), backend='onnx', model_kwargs={'session_options': options, 'quantize': GRAPHS[graph]}
        )
        assert isinstance(generator.backend, OnnxBackend)
        timed_passes(generator.backend, ids, reps=1)
        events = json.loads(Path(generator.backend.session.end_profiling()).read_text())
        metrics |= {f'{graph}_{key}': value for key, value in profile_shares(events, ids.shape[1] - 1, vocab_size)}
    return metrics


def profile_shares(events: list[dict[str, Any]], steps: int, vocab_size: int) -> list[tuple[str, float]]:
    """From the events of ONNX Runtime's profile: the mean wall time of the last `steps` runs, their mean kernel time,
    the share of kernel time of each operator type, and of the nodes whose output is `vocab_size` wide."""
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
    ]


# --- the command ------------------------------------------------------------------------------------------------


def cpu_conditions() -> dict[str, Any]:
    usable = len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else os.cpu_count()
    model = platform.processor()
    cpuinfo = Path('/proc/cpuinfo')
    if cpuinfo.is_file():
        model = next((line.split(':', 1)[1].strip() for line in cpuinfo.read_text().splitlines()
                      if line.startswith('model name')), model)  # fmt: skip
    return {'cpu': model, 'usable_cpus': usable, 'load_start': os.getloadavg()[0]}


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
    if analysis in ('latency', 'profile'):
        import onnxruntime as ort

        conditions |= {'onnxruntime_version': ort.__version__, 'batch': 1, 'tokens_fed': BLOCK - 1}
        if analysis == 'latency' and conditions['usable_cpus'] < max(THREADS):
            raise ValueError(
                f'{analysis} times {max(THREADS)} threads, but the process may use {conditions["usable_cpus"]} CPUs'
            )
        texts = dev_texts(validation_file)
        ids = timing_text(texts, tokenizer)
        with tempfile.TemporaryDirectory() as directory:
            export_graphs(run_dir, Path(directory))
            if analysis == 'latency':
                conditions |= {
                    'threads': list(THREADS),
                    'reps': REPS,
                    'step_ranges': [f'{low}-{high - 1}' for low, high in STEP_RANGES],
                }
                metrics = latency_metrics(Path(directory), ids, bytes_per_token(texts, tokenizer))
            else:
                conditions |= {'threads': [1], 'reps': 1}
                vocab_size = json.loads((run_dir / 'config.json').read_text())['vocab_size']
                metrics = profile_metrics(Path(directory), ids, vocab_size)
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
    parser.add_argument('--train_blocks', help='tokens: the token block directory to count (fineweb_000).')
    parser.add_argument('--output_file', type=Path, help='Default: RUN_DIR/analysis_<analysis>.json.')
    args = parser.parse_args(argv)
    input_variants.register()
    result = run(args.analysis, args.run_dir, args.validation_file, args.train_blocks)
    path = args.output_file or args.run_dir / f'analysis_{args.analysis}.json'
    partial = path.with_name(f'{path.name}.partial')
    partial.write_text(json.dumps(result, indent=2) + '\n')
    os.replace(partial, path)
    print(json.dumps(result['metrics'], indent=1))


if __name__ == '__main__':
    main()
