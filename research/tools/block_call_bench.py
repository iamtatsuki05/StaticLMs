"""Time one call of the exported decode step that takes L new positions after a cache of C positions (P3, pilot Q0).

    PYTHONPATH=research python research/tools/block_call_bench.py OUT [--sizes S0 ... S7] [--model NAME=DIR ...] \
        [--quantize output linear] [--threads 1 4] [--contexts 64 256 512] [--positions 1 2 4 8 16 32 64 128] \
        [--rounds 7] [--calls 5] [--work DIR]

Each model is a size of the lfm2 ladder (`scaling.SIZE[...].lfm2_config()`) with random weights (seed 0), or a saved
`StaticLMForCausalLM` given as `--model NAME=DIR` (only read). It is exported under `--work` (a temporary directory by
default) with `export_onnx_model` and `export_dynamic_quantized_onnx_model(layers=...)` for each `--quantize`, and
opened with `OnnxBackend.from_pretrained` on `step_time.session_options` of each thread count without spinning, as
every session here.
Per model, int8 setting and thread count:

- `step`: one call of the graph with L new positions after a cache of C, as a tuned decoder runs it: every input and
  output bound once with IOBinding to preallocated arrays, the cache buffers holding the C positions and room for
  L, and the call's keys, values and convolution states copied into place after it. The graph scores the last
  position only.
- `output`: the model's own output layer, quantized as `export_dynamic_quantized_onnx_model` quantizes it, on L rows,
  run alone with IOBinding. A call that scores all L positions costs about step(L) - output(1) + output(L).
- `library`: one step of `OnnxBackend.logits` (the library's loop) after a prompt of C tokens: the mean over 64 steps,
  which grow its cache once as it does every 64 positions.
- `sample` (once per round, no model): exact sampling of one row of the vocabulary in float64 by the inverse of the
  cumulative distribution, per row, in batches of 1, 4 and 16 rows.

In each of `--rounds` rounds every (what, C, L) of a model, int8 setting and thread count is measured once, in a fresh
random order; a value is the median of `--calls` calls after one call that is not timed (`library` is a mean, as
above). Before timing, the tuned call's scores at every (C, L) are checked against `OnnxBackend.logits` on the same
tokens; the tool exits 1 if they differ.

Writes OUT/blockcall.csv (`model,quantize,threads,what,context,positions,round,ms`), OUT/profile.csv (ONNX Runtime's
profile of `step` at the largest context, `calls` calls per L: kernel ms per call by operator type, and `run` for the
whole call inside ONNX Runtime) and OUT/run.json (versions, machine type, affinity, load, arguments). The buffers
of `step` are exactly C + L long and C is the same on every call, so step(1), the unit of P3's design, is a lower
bound for a loop whose cache grows. With the defaults C + L reaches 640, past the ladder's trained 512 positions: the
timing does not depend on it, but no real decode of these models runs those cells.
"""

import argparse
import csv
import functools
import json
import os
import platform
import random
import shutil
import sys
import tempfile
import time
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnx import TensorProto, helper, numpy_helper
from onnxruntime.quantization import QuantType, quantize_dynamic

from staticlms import StaticLMConfig, StaticLMForCausalLM, export_dynamic_quantized_onnx_model, export_onnx_model
from staticlms.backend.onnx import OnnxBackend
from staticlms_research import input_variants
from staticlms_research.scaling import SIZE
from staticlms_research.step_time import session_options

FIELDS = ['model', 'quantize', 'threads', 'what', 'context', 'positions', 'round', 'ms']
SAMPLE_ROWS = (1, 4, 16)
LIBRARY_STEPS = 64
TOLERANCE = 1e-4


def save_model(name: str, source: str, work: Path) -> Path:
    """Write the model under `work/name` (random weights of a ladder size, or a copy of a saved model's files)."""
    directory = work / name
    if (directory / 'model.safetensors').exists():
        return directory
    directory.mkdir(parents=True)
    if source in SIZE:
        torch.manual_seed(0)
        StaticLMForCausalLM(StaticLMConfig(**SIZE[source].lfm2_config())).save_pretrained(directory)
    else:
        for path in Path(source).iterdir():
            if path.suffix == '.json' or path.name == 'model.safetensors':
                shutil.copy(path, directory)
    export_onnx_model(str(directory))
    return directory


def output_layer(model_dir: Path, path: Path) -> None:
    """Write the model's output layer (x W^T + b) as an ONNX graph with W in int8, as the step graph's is quantized."""
    model = StaticLMForCausalLM.from_pretrained(str(model_dir))
    head = model.lm_head
    if not isinstance(head, torch.nn.Linear):
        raise TypeError(f'only a learned output layer is timed, not {type(head).__name__}')
    weight = head.weight.detach().float().numpy().T.copy()
    bias = head.bias.detach().float().numpy() if head.bias is not None else np.zeros(weight.shape[1], np.float32)
    x = helper.make_tensor_value_info('x', TensorProto.FLOAT, ['rows', weight.shape[0]])
    y = helper.make_tensor_value_info('y', TensorProto.FLOAT, ['rows', weight.shape[1]])
    nodes = [
        helper.make_node('MatMul', ['x', 'W'], ['xw'], name='output'),
        helper.make_node('Add', ['xw', 'b'], ['y']),
    ]
    inits = [numpy_helper.from_array(weight, 'W'), numpy_helper.from_array(bias, 'b')]
    graph = helper.make_graph(nodes, 'output', [x], [y], inits)
    with tempfile.TemporaryDirectory() as scratch:
        float_path = Path(scratch) / 'output.onnx'
        onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid('', 17)]), float_path)
        quantize_dynamic(
            float_path, path, nodes_to_quantize=['output'], per_channel=False, weight_type=QuantType.QInt8
        )


def causal_bias(length: int) -> np.ndarray:
    return np.where(np.tri(length, dtype=bool), np.float32(0), np.float32(-np.inf))[None]


class Step:
    """The graph's inputs and outputs for one call of `positions` new tokens after a prefilled context, bound once."""

    def __init__(self, session: Any, prefill: list[np.ndarray], context: int, positions: int, vocab: int) -> None:
        rng = np.random.default_rng(positions)
        names = [i.name for i in session.get_inputs()][4:]
        self.session, self.context, self.positions = session, context, positions
        self.conv = [name.endswith('.conv') for name in names]
        self.past = []
        for state, conv in zip(prefill, self.conv, strict=True):
            if conv:
                self.past.append(state.copy())
            else:
                buffer = np.zeros((*state.shape[:2], context + positions, state.shape[3]), np.float32)
                buffer[:, :, :context] = state
                self.past.append(buffer)
        self.out = [np.empty(s.shape if c else (*s.shape[:2], positions, s.shape[3]), np.float32)
                    for s, c in zip(prefill, self.conv, strict=True)]  # fmt: skip
        self.logits = np.empty((1, vocab), np.float32)
        past_bias = np.zeros((1, context + positions), np.float32)
        past_bias[:, context:] = -np.inf
        feed = {
            'input_ids': rng.integers(0, vocab, (1, positions)),
            'position_ids': np.arange(context, context + positions)[None],
            'past_bias': past_bias,
            'new_bias': causal_bias(positions),
        }
        self.input_ids = feed['input_ids']
        self.binding = session.io_binding()
        for name, array in [*feed.items(), *zip(names, self.past, strict=True)]:
            self.binding.bind_ortvalue_input(name, ort.OrtValue.ortvalue_from_numpy(array))
        outputs = [o.name for o in session.get_outputs()]
        for name, array in zip(outputs, [self.logits, *self.out], strict=True):
            self.binding.bind_ortvalue_output(name, ort.OrtValue.ortvalue_from_numpy(array))

    def __call__(self) -> None:
        self.session.run_with_iobinding(self.binding)
        end = self.context + self.positions
        for past, out, conv in zip(self.past, self.out, self.conv, strict=True):
            if conv:
                past[...] = out
            else:
                past[:, :, self.context : end] = out


class Output:
    """The output layer's graph on `rows` rows, its input and output bound once."""

    def __init__(self, session: Any, rows: int, vocab: int) -> None:
        width = session.get_inputs()[0].shape[1]
        self.x = np.random.default_rng(rows).standard_normal((rows, width)).astype(np.float32)
        self.y = np.empty((rows, vocab), np.float32)
        self.session, self.binding = session, session.io_binding()
        self.binding.bind_ortvalue_input('x', ort.OrtValue.ortvalue_from_numpy(self.x))
        self.binding.bind_ortvalue_output('y', ort.OrtValue.ortvalue_from_numpy(self.y))

    def __call__(self) -> None:
        self.session.run_with_iobinding(self.binding)


def prefill(session: Any, ids: np.ndarray) -> list[np.ndarray]:
    """The cache after `ids` (1, C): each attention layer's keys and values, each convolution's last inputs."""
    feed: dict[str, np.ndarray] = {
        'input_ids': ids,
        'position_ids': np.arange(ids.shape[1])[None],
        'past_bias': np.zeros((1, 0), np.float32),
        'new_bias': causal_bias(ids.shape[1]),
    }
    for i in session.get_inputs()[4:]:
        shape = (1, i.shape[1], i.shape[2]) if i.name.endswith('.conv') else (1, i.shape[1], 0, i.shape[3])
        feed[i.name] = np.zeros(shape, np.float32)
    return list(session.run(None, feed)[1:])


def check(backend: OnnxBackend, ids: np.ndarray, step: Step) -> float:
    """Largest difference between the tuned call's scores and the library's after the same tokens, over the largest
    score (at least 1)."""
    step()
    backend.reset()
    backend.logits(ids, np.arange(ids.shape[1])[None])
    expected = backend.logits(step.input_ids, np.arange(step.context, step.context + step.positions)[None])
    return float(np.abs(step.logits - expected).max() / max(1.0, np.abs(expected).max()))


def sample(logits: np.ndarray, uniform: np.ndarray) -> np.ndarray:
    """One token per row of `logits`, drawn exactly in float64: the first index whose cumulative probability exceeds
    the row's uniform number in [0, 1)."""
    x = logits.astype(np.float64)
    x -= x.max(axis=-1, keepdims=True)
    np.exp(x, out=x)
    cumulative = np.cumsum(x, axis=-1)
    return np.array([np.searchsorted(c, u * c[-1], side='right') for c, u in zip(cumulative, uniform, strict=True)])


def median_ms(fn: Callable[[], object], calls: int) -> float:
    fn()
    times = []
    for _ in range(calls):
        start = time.perf_counter()
        fn()
        times.append(time.perf_counter() - start)
    return 1e3 * float(np.median(times))


def library_ms(backend: OnnxBackend, ids: np.ndarray, vocab: int) -> float:
    backend.reset()
    backend.logits(ids, np.arange(ids.shape[1])[None])
    tokens = np.random.default_rng(1).integers(0, vocab, (LIBRARY_STEPS, 1, 1))
    start = time.perf_counter()
    for i, token in enumerate(tokens):
        backend.logits(token, np.array([[ids.shape[1] + i]]))
    return 1e3 * (time.perf_counter() - start) / LIBRARY_STEPS


def profile(model_dir: Path, quantize: str, threads: int, ids: np.ndarray, positions: list[int], calls: int,
            vocab: int, work: Path) -> list[dict[str, Any]]:  # fmt: skip
    options = session_options(threads, spinning=False)
    options.enable_profiling = True
    options.profile_file_prefix = str(work / f'profile_{model_dir.name}_{quantize}_{threads}')
    path = model_dir / 'onnx' / f'model_qint8_{quantize}.onnx'
    session = ort.InferenceSession(str(path), options, providers=['CPUExecutionProvider'])
    labels: list[int | None] = [None]
    state = prefill(session, ids)
    for length in positions:
        step = Step(session, state, ids.shape[1], length, vocab)
        step()
        labels.append(None)
        for _ in range(calls):
            step()
            labels.append(length)
    events = json.loads(Path(session.end_profiling()).read_text())
    runs = sorted((e for e in events if e.get('name') == 'model_run'), key=lambda e: e['ts'])
    if len(runs) != len(labels):
        raise RuntimeError(f'the profile has {len(runs)} runs, {len(labels)} were made')
    totals: dict[tuple[int, str], float] = defaultdict(float)
    starts = [r['ts'] for r in runs]
    for e in events:
        if e.get('cat') == 'Node' and e['name'].endswith('_kernel_time'):
            label = labels[int(np.searchsorted(starts, e['ts'], side='right')) - 1]
            if label is not None:
                totals[(label, e['args']['op_name'])] += e['dur'] / 1e3
    for run, label in zip(runs, labels, strict=True):
        if label is not None:
            totals[(label, 'run')] += run['dur'] / 1e3
    return [
        {'model': model_dir.name, 'quantize': quantize, 'threads': threads, 'context': ids.shape[1],
         'positions': length, 'op': op, 'ms': ms / calls}
        for (length, op), ms in sorted(totals.items())
    ]  # fmt: skip


def bench(
    name: str, model_dir: Path, args: argparse.Namespace, work: Path
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int]:
    """Rows of blockcall.csv and profile.csv for one model, and the number of failed checks."""
    vocab = StaticLMConfig.from_pretrained(str(model_dir)).vocab_size
    output_path = work / f'{name}_output_qint8.onnx'
    output_layer(model_dir, output_path)
    contexts = {c: np.random.default_rng(c).integers(0, vocab, (1, c)) for c in args.contexts}
    rows: list[dict[str, Any]] = []
    profiles: list[dict[str, Any]] = []
    failed = 0
    for quantize in args.quantize:
        export_dynamic_quantized_onnx_model(str(model_dir), layers=quantize)
        for threads in args.threads:
            backend = OnnxBackend.from_pretrained(
                str(model_dir), quantize=quantize, session_options=session_options(threads, spinning=False)
            )
            # Every session of a run sleeps when idle: they alternate call by call, so a spinning pool would take the
            # cores of the next call (round times of one step value fell into two clusters 2x apart at 4 threads),
            # and the step's and the output layer's times are added and subtracted.
            output = ort.InferenceSession(
                str(output_path), session_options(threads, spinning=False), providers=['CPUExecutionProvider']
            )
            states = {c: prefill(backend.session, ids) for c, ids in contexts.items()}
            for c in args.contexts:
                for n in args.positions:
                    difference = check(backend, contexts[c], Step(backend.session, states[c], c, n, vocab))
                    if not difference <= TOLERANCE:
                        print(f'FAIL {name} {quantize} {threads} C={c} L={n}: tuned scores differ by '
                              f'{difference:.3g}', file=sys.stderr)  # fmt: skip
                        failed += 1
            cells = [('step', c, n) for c in args.contexts for n in args.positions]
            cells += [('output', 0, n) for n in args.positions] + [('library', c, 1) for c in args.contexts]
            rng = random.Random(f'{name}/{quantize}/{threads}')
            for round_ in range(args.rounds):
                rng.shuffle(cells)
                for what, context, positions in cells:
                    if what == 'step':
                        ms = median_ms(Step(backend.session, states[context], context, positions, vocab), args.calls)
                    elif what == 'output':
                        ms = median_ms(Output(output, positions, vocab), args.calls)
                    else:
                        ms = library_ms(backend, contexts[context], vocab)
                    rows.append({'model': name, 'quantize': quantize, 'threads': threads, 'what': what,
                                 'context': context, 'positions': positions, 'round': round_, 'ms': ms})  # fmt: skip
            profiles += profile(
                model_dir, quantize, threads, contexts[max(args.contexts)], args.positions, args.calls, vocab, work
            )
            print(f'{name} {quantize} threads {threads}: done', flush=True)
    return rows, profiles, failed


def sample_rows(rounds: int, calls: int, vocab: int) -> list[dict[str, Any]]:
    rng = np.random.default_rng(0)
    rows = []
    for round_ in range(rounds):
        for n in SAMPLE_ROWS:
            logits = rng.standard_normal((n, vocab)).astype(np.float32)
            uniform = rng.random(n)
            ms = median_ms(functools.partial(sample, logits, uniform), calls) / n
            rows.append({'model': '', 'quantize': '', 'threads': 1, 'what': 'sample', 'context': 0, 'positions': n,
                         'round': round_, 'ms': ms})  # fmt: skip
    return rows


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def parse_arguments(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('out', type=Path)
    parser.add_argument('--sizes', nargs='*', default=[], choices=sorted(SIZE))
    parser.add_argument('--model', action='append', default=[], metavar='NAME=DIR')
    parser.add_argument('--quantize', nargs='+', default=['output'], choices=['output', 'linear'])
    parser.add_argument('--threads', type=int, nargs='+', default=[1, 4])
    parser.add_argument('--contexts', type=int, nargs='+', default=[64, 256, 512])
    parser.add_argument('--positions', type=int, nargs='+', default=[1, 2, 4, 8, 16, 32, 64, 128])
    parser.add_argument('--rounds', type=int, default=7)
    parser.add_argument('--calls', type=int, default=5)
    parser.add_argument('--vocab', type=int, default=29528, help='vocabulary of the sampling rows')
    parser.add_argument('--work', type=Path, help='where the exports go (default: a temporary directory)')
    args = parser.parse_args(argv)
    models = [(size, size) for size in args.sizes]
    for item in args.model:
        name, sep, directory = item.partition('=')
        if not sep or name in SIZE or not Path(directory, 'config.json').exists():
            parser.error(f'--model takes NAME=DIR, NAME not a size and DIR a saved model, not {item!r}')
        models.append((name, directory))
    if not models:
        parser.error('give --sizes or --model')
    if 1 not in args.positions:
        parser.error('--positions must include 1, the unit')
    args.models = models
    return args


def main(argv: list[str] | None = None) -> int:
    input_variants.register()
    args = parse_arguments(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    loads = [os.getloadavg()]
    run = {
        'onnxruntime': ort.__version__,
        'numpy': np.__version__,
        'torch': torch.__version__,
        'machine': platform.machine(),
        'cpus': sorted(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else os.cpu_count(),
        # Names only: a directory would put a user name into the record.
        'arguments': {k: v for k, v in vars(args).items() if k not in ('out', 'work', 'model', 'models')},
        'models': [name if name == source else f'{name} (saved model)' for name, source in args.models],
        'spinning': 'off, every session',
    }
    rows = sample_rows(args.rounds, args.calls, args.vocab)
    profiles: list[dict[str, Any]] = []
    failed = 0
    with tempfile.TemporaryDirectory() as scratch:
        work = args.work or Path(scratch)
        for name, source in args.models:
            model_rows, model_profiles, model_failed = bench(name, save_model(name, source, work), args, work)
            rows, profiles, failed = rows + model_rows, profiles + model_profiles, failed + model_failed
    loads.append(os.getloadavg())
    run |= {'load_average': loads, 'failed_checks': failed}
    write_csv(args.out / 'blockcall.csv', rows, FIELDS)
    write_csv(args.out / 'profile.csv', profiles, ['model', 'quantize', 'threads', 'context', 'positions', 'op', 'ms'])
    (args.out / 'run.json').write_text(json.dumps(run, indent=1) + '\n')
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
