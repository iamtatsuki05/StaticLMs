"""Export, check, count and time the CPU decode step of the round-3 pilots (`p1-arch-exploration-3.md`) beside the
Llama body at S2, with random weights: `llama` (StaticLM, the reference), `llama-deep2` (8 unshared layers),
`llama-loop2` (4 layers run twice) and `ngram` (StaticLM with the N-gram rows; trained or frozen, the graph is the
same).

    PYTHONPATH=src:research python research/tools/arch3_step_onnx.py [--threads 1 4] [--reps 5] [--output rows.jsonl]

Each model is exported in float32 and with int8 weights in the output layer (`int8-output`) and in every linear
layer (`int8-linear`), by ONNX Runtime's dynamic quantization. The Llama bodies go through staticlm's own export: the
looped body as `loop_body.unrolled`, the plain Llama body of 8 layers whose layers 4-7 hold the tensors of 0-3, so
that its graph holds each weight once. The N-gram step is staticlm's Llama step with the input layer reading a window
of the two tokens before the new one besides it (`input_ids` `(B, 3)`), which the runner keeps.

Checks: every float graph, fed 40 random tokens one at a time, gives the PyTorch model's logits of the whole sequence
within 1e-4 (exit 1 otherwise). Counts, from each float graph: multiply-adds per token in the matrices (every MatMul
or Gemm with a weight runs once per decoded token), the attention's per earlier token, and the bytes of its weights
(each stored tensor once). Timing as round 2's `mixer_step_onnx.py`: one pass of 512 random tokens from the empty
cache, each step's `session.run` timed, the models, graphs and thread counts interleaved in every round, the first
round a warm-up; per model, graph and threads the median over rounds of the mean step over positions 1-64, 65-272,
448-510 and 1-510, and the range over rounds.
"""

import argparse
import json
import statistics
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import torch
from mixer_step_onnx import RANGES, TimedSession, node_count
from onnxruntime.quantization import QuantType, quantize_dynamic

import staticlm_research  # noqa: F401 (registers the looped body)
from staticlm import StaticLMConfig, StaticLMForCausalLM
from staticlm.backend.onnx import ONNX_OPSET, OnnxBackend, _cache_names, _DecodeStep, _export, _layer_states
from staticlm.backend.quantize import _output_layer
from staticlm_research import input_variants
from staticlm_research.input_variants import NgramInput
from staticlm_research.loop_body import unrolled

CONFIGS = Path(__file__).parents[1] / 'config' / 'model'
LLAMA_S2 = {'hidden_size': 256, 'num_hidden_layers': 4, 'num_attention_heads': 4, 'num_key_value_heads': 4}
MODELS: dict[str, tuple[str, dict[str, Any]]] = {
    'llama': ('lm_llama.json', {}),
    'llama-deep2': ('lm_llama.json', {'num_hidden_layers': 8}),
    'llama-loop2': ('arch3/lm_llama_loop2.json', {}),
    'ngram': ('lm_llama.json', {'input_embedding': 'static_small_ngram_frozen'}),
}
BLOCK, CHECK_TOKENS, TOLERANCE = 512, 40, 1e-4


def build(name: str) -> StaticLMForCausalLM:
    """A random-weight S2 model of `name`, its static table N(0, 0.1^2) as round 2's timing models."""
    path, changes = MODELS[name]
    config = json.loads((CONFIGS / path).read_text())
    config['text_config'] |= {k: v for k, v in changes.items() if k in LLAMA_S2}
    config |= {k: v for k, v in changes.items() if k not in LLAMA_S2}
    torch.manual_seed(0)
    return StaticLMForCausalLM(StaticLMConfig(**config), torch.randn(29528, 256) * 0.1).float().eval()


class _Window(torch.nn.Module):
    """The N-gram input reading `(B, 2 + T)` ids: the two tokens before the new ones, then the new ones."""

    def __init__(self, inner: NgramInput) -> None:
        super().__init__()
        self.inner = inner

    def forward(self, window: torch.Tensor, static_table: torch.Tensor | None) -> torch.Tensor:
        return self.inner(window[:, 2:], static_table, history=window[:, :2])


def export_window_step(model: StaticLMForCausalLM, path: Path) -> None:
    """staticlm's Llama decode step of one new token, its `input_ids` the window `(B, 3)` that `_Window` reads."""
    inner = model.model.input_embedding
    assert isinstance(inner, NgramInput)
    step = _DecodeStep(model).eval()
    model.model.input_embedding = _Window(inner)
    try:
        states = _layer_states(model.config.get_text_config())
        text = model.config.get_text_config()
        heads, head_dim = text.num_key_value_heads, text.hidden_size // text.num_attention_heads
        batch, capacity = torch.export.Dim('batch'), torch.export.Dim('capacity')
        kinds = [kind for layer in states for kind in layer]
        example = (
            torch.zeros(2, 3, dtype=torch.long),
            torch.tensor([[4], [4]]),
            torch.tensor([[0.0, 0.0, -torch.inf, -torch.inf]] * 2),
            torch.zeros(2, 1, 1),
            *[torch.zeros(2, heads, 4, head_dim) for _ in kinds],
        )
        shapes = (
            {0: batch},
            {0: batch},
            {0: batch, 1: capacity},
            {0: batch},
            tuple({0: batch, 2: capacity} for _ in kinds),
        )
        with torch.no_grad():
            program = torch.onnx.export(
                step,
                example,
                dynamo=True,
                opset_version=ONNX_OPSET,
                input_names=['input_ids', 'position_ids', 'past_bias', 'new_bias', *_cache_names('past', states)],
                output_names=['logits', *_cache_names('new', states)],
                dynamic_shapes=shapes,
                external_data=False,
                verbose=False,
            )
        assert program is not None
        program.save(str(path))
    finally:
        model.model.input_embedding = inner


class WindowBackend(OnnxBackend):
    """staticlm's backend for the N-gram step: it feeds the window of the two tokens before each new one, `vocab_size`
    for a token before the first."""

    def __init__(self, session: Any, vocab_size: int) -> None:
        super().__init__(session)
        self.vocab_size = vocab_size
        self._history: np.ndarray | None = None

    def logits(
        self, input_ids: np.ndarray, position_ids: np.ndarray, attention_mask: np.ndarray | None = None
    ) -> np.ndarray:
        assert input_ids.shape[1] == 1 and attention_mask is None
        if self._history is None:
            self._history = np.full((input_ids.shape[0], 2), self.vocab_size, dtype=np.int64)
        self._window = np.concatenate([self._history, input_ids], axis=1)
        out = super().logits(input_ids, position_ids)
        self._history = self._window[:, 1:]
        return out

    def _run(
        self, input_ids: np.ndarray, position_ids: np.ndarray, new_bias: np.ndarray, positions: np.ndarray
    ) -> list[np.ndarray]:
        return super()._run(self._window, position_ids, new_bias, positions)

    def reset(self) -> None:
        super().reset()
        self._history = None


def store_weights_once(path: Path) -> None:
    """Rewrite the graph at `path` so that a weight used by several MatMuls (the looped body's) is stored once.

    The exporter writes such a weight either as one initializer behind a Transpose node per use, which ONNX Runtime
    would fold into a copy per use and which the quantizer leaves in float, or as one folded copy per use. Each
    Transpose of a 2-D initializer that feeds MatMuls only becomes one transposed initializer, and 2-D initializers of
    equal values become one.
    """
    model = onnx.load(path)
    graph = model.graph
    weights = {t.name: t for t in graph.initializer}
    consumers: dict[str, list[Any]] = {}
    for node in graph.node:
        for name in node.input:
            consumers.setdefault(name, []).append(node)
    transposed: dict[str, str] = {}
    kept = []
    for node in graph.node:
        users = consumers.get(node.output[0], [])
        perm = [list(a.ints) for a in node.attribute if a.name == 'perm']
        if (
            node.op_type == 'Transpose'
            and node.input[0] in weights
            and len(weights[node.input[0]].dims) == 2
            and perm in ([], [[1, 0]])
            and users
            and all(u.op_type == 'MatMul' and list(u.input).index(node.output[0]) == 1 for u in users)
        ):
            source = node.input[0]
            if source not in transposed:
                transposed[source] = f'{source}.transposed'
                array = np.ascontiguousarray(onnx.numpy_helper.to_array(weights[source]).T)
                graph.initializer.append(onnx.numpy_helper.from_array(array, transposed[source]))
            for user in users:
                user.input[1] = transposed[source]
            continue
        kept.append(node)
    del graph.node[:]
    graph.node.extend(kept)
    first: dict[tuple[Any, ...], str] = {}
    same: dict[str, str] = {}
    for tensor in graph.initializer:
        if len(tensor.dims) == 2:
            array = onnx.numpy_helper.to_array(tensor)
            same[tensor.name] = first.setdefault((array.shape, array.dtype.str, array.tobytes()), tensor.name)
    for node in graph.node:
        for i, name in enumerate(node.input):
            node.input[i] = same.get(name, name)
    used = {name for node in graph.node for name in node.input} | {o.name for o in graph.output}
    for tensor in [t for t in graph.initializer if t.name not in used]:
        graph.initializer.remove(tensor)
    onnx.save(model, path)


def quantize(float_path: Path, path: Path, layers: str) -> None:
    """Dynamic int8 weights in the output layer (`output`) or in every MatMul and Gemm with a weight (`linear`);
    refuses a graph in which any selected node stays float."""
    graph = onnx.load(float_path).graph
    weights = {t.name: tuple(t.dims) for t in graph.initializer}
    if layers == 'output':
        selected = [n.name for n in _output_layer(graph, weights)]
    else:
        selected = [n.name for n in graph.node if n.op_type in ('MatMul', 'Gemm') and n.input[1] in weights]
    quantize_dynamic(
        float_path,
        path,
        op_types_to_quantize=['MatMul', 'Gemm'],
        nodes_to_quantize=selected,
        per_channel=False,
        weight_type=QuantType.QInt8,
    )
    integer = sum(n.op_type == 'MatMulInteger' for n in onnx.load(path).graph.node)
    if not selected or integer != len(selected):
        raise ValueError(f'{integer} of the {len(selected)} selected matrices of {float_path} became int8')


def counts(path: Path) -> dict[str, int]:
    """From the float graph at `path`: multiply-adds per decoded token in the weight matrices, attention
    multiply-adds per earlier token, and the bytes of the stored float32 weights (tables included, each tensor
    once)."""
    graph = onnx.load(path).graph
    weights = {t.name: int(np.prod(t.dims)) for t in graph.initializer}
    matrices = [n.input[1] for n in graph.node if n.op_type in ('MatMul', 'Gemm') and n.input[1] in weights]
    caches = [i for i in graph.input if i.name.startswith('past.') and i.name.endswith('.key')]
    heads, head_dim = (caches[0].type.tensor_type.shape.dim[k].dim_value for k in (1, 3))
    return {
        'matrix_macs': sum(weights[name] for name in matrices),
        # Scores and their use: a product of each head's query, then of its weights, with each earlier position.
        'attention_macs_per_position': 2 * len(caches) * heads * head_dim,
        'weight_bytes': 4 * sum(weights.values()),
    }


def check(model: StaticLMForCausalLM, backend: OnnxBackend, length: int = CHECK_TOKENS) -> float:
    """The largest difference between the graph's logits, fed `length` random tokens one at a time, and the model's
    on the whole sequence."""
    ids = torch.randint(0, model.config.vocab_size, (2, length), generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        expected = model(ids).logits.numpy()
    backend.reset()
    worst = 0.0
    for t in range(length):
        scores = backend.logits(ids[:, t : t + 1].numpy(), np.full((2, 1), t, dtype=np.int64))
        worst = max(worst, float(np.abs(scores - expected[:, t]).max()))
    return worst


def open_backend(name: str, path: Path, threads: int, vocab_size: int) -> OnnxBackend:
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    session = TimedSession(ort.InferenceSession(str(path), options, providers=['CPUExecutionProvider']))
    return WindowBackend(session, vocab_size) if name == 'ngram' else OnnxBackend(session)


def one_pass(backend: OnnxBackend, ids: np.ndarray) -> list[float]:
    backend.reset()
    session = backend.session
    assert isinstance(session, TimedSession)
    session.times.clear()
    for t in range(ids.shape[1] - 1):
        scores = backend.logits(ids[:, t : t + 1], np.full((1, 1), t, dtype=np.int64))
    if not np.isfinite(scores).all():
        raise ValueError('the graph gave a score that is not finite')
    return list(session.times)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--models', nargs='+', choices=list(MODELS), default=list(MODELS))
    parser.add_argument('--threads', type=int, nargs='+', default=[1, 4])
    parser.add_argument('--reps', type=int, default=5)
    parser.add_argument('--output')
    args = parser.parse_args()
    input_variants.register()
    status, rows = 0, []
    ids = np.random.default_rng(0).integers(0, 29528, (1, BLOCK), dtype=np.int64)
    with tempfile.TemporaryDirectory() as scratch:
        runners = []
        for name in args.models:
            model = build(name)
            directory = Path(scratch) / name
            if name == 'ngram':
                directory.mkdir()
                float_path = directory / 'model.onnx'
                export_window_step(model, float_path)
            else:
                # staticlm's export, which also checks its step against the model's own decode with a cache.
                float_path = _export(unrolled(model) if name == 'llama-loop2' else model, directory, None)
            store_weights_once(float_path)
            graphs = {'float': float_path}
            for layers in ('output', 'linear'):
                graphs[f'int8-{layers}'] = float_path.with_name(f'model_int8_{layers}.onnx')
                quantize(float_path, graphs[f'int8-{layers}'], layers)
            worst = check(model, open_backend(name, float_path, 4, model.config.vocab_size))
            status |= not worst <= TOLERANCE
            record = {'model': name, 'params_trainable': model.num_parameters(), 'check_max_abs_diff': worst}
            record |= counts(float_path)
            for graph, path in graphs.items():
                row = record | {'graph': graph, 'nodes': node_count(path), 'file_bytes': path.stat().st_size}
                print(json.dumps(row), flush=True)
                for threads in args.threads:
                    runners.append(({**row, 'threads': threads}, open_backend(name, path, threads, 29528)))
        passes: list[list[list[float]]] = [[] for _ in runners]
        for round_ in range(args.reps + 1):
            for i, (_, backend) in enumerate(runners):
                times = one_pass(backend, ids)
                if round_:  # the first round warms up
                    passes[i].append(times)
        for (row, _), timed in zip(runners, passes, strict=True):
            for label, (low, high) in RANGES.items():
                per_pass = [1000 * statistics.fmean(p[low:high]) for p in timed]
                row[f'{label}_ms'] = statistics.median(per_pass)
                row[f'{label}_range'] = [min(per_pass), max(per_pass)]
            rows.append(row)
            print(json.dumps({k: row[k] for k in ('model', 'graph', 'threads', 'ctx1-510_ms', 'ctx1-510_range')}))
    if args.output:
        with open(args.output, 'a') as f:
            f.writelines(json.dumps(row) + '\n' for row in rows)
    sys.exit(status)


if __name__ == '__main__':
    main()
