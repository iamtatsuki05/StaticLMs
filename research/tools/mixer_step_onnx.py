"""Export, check and time the CPU decode step of saved `StaticLMForCausalLM` models side by side: mixer bodies
(`staticlm_research.mixer_body`) through `MixerStep`, and the bodies staticlm exports itself (GPT-2, Llama, LFM2)
through `export_onnx_model` and its `OnnxBackend`, so that the round-2 candidates and their references are timed in
one process, on one machine, by one loop.

    PYTHONPATH=research python research/tools/mixer_step_onnx.py RUN_DIR [RUN_DIR ...] --data DEV.parquet \
        [--check_blocks 100] [--threads 1 4] [--reps 3] [--output timings.jsonl]

For each model, into a temporary directory (the run directories are only read):

1. Exports the step in float32, and a copy whose output layer's matrix is int8 (`quantize_dynamic` of that one node
   for a mixer body, as `recurrent_step_onnx.py` does; `export_dynamic_quantized_onnx_model(layers='output')` for a
   staticlm export, which also checks its graph against the model).
2. Mixer bodies: checks the float graph, fed one token at a time over the first `--check_blocks` dev blocks of 512
   (cut as `staticlm eval` cuts them), against the PyTorch model on whole blocks; exits 1 above 1e-4 in CE. The int8
   graph's CE is printed beside it, each block scored alone as a single request decodes (dynamic quantization scales
   a layer's input over the whole batch).
3. Times one 512-token text (the first of the data with 512 tokens, no special tokens) one token at a time from the
   initial state, a step as `staticlm_research.step_time` defines it: one call of the runner (`MixerRunner.logits` or
   staticlm's `OnnxBackend.logits`), its cache bookkeeping included. The models are interleaved: every round runs one
   pass of every model, graph and thread count, in an order reversed every round, so that a change of the node's load
   reaches all of them alike; the first round warms up. Reported per model, graph and thread count, with the
   definition and the protocol (`step_time.CONDITIONS`, `reps`): the
   median over rounds of the mean step time over positions 1-64, 65-272, 448-510 and 1-510 (the step at index t reads
   t earlier tokens), and the graph's node count. `--length L` (above 512) decodes L random token ids instead, for
   random-weight models whose configs accept L positions, and reports positions 1-64, the last 64 and all.
"""

import argparse
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import pyarrow.parquet as pq
import torch
from recurrent_step_onnx import dev_blocks, quantize_output
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedTokenizerBase

import staticlm_research  # noqa: F401 (registers the research bodies)
from staticlm import StaticLMForCausalLM
from staticlm.backend.onnx import ONNX_OPSET, OnnxBackend
from staticlm_research.analyses import export_graphs, graph_file
from staticlm_research.mixer_body import MixerBody, MixerStep
from staticlm_research.step_time import CONDITIONS, alternate, decode_pass, range_medians, session_options

BLOCK = 512
RANGES = {'ctx1-64': (1, 65), 'ctx65-272': (65, 273), 'ctx448-510': (448, 511), 'ctx1-510': (1, 511)}


def ranges(length: int) -> dict[str, tuple[int, int]]:
    """The positions whose step times are averaged: `RANGES` for a block of 512, else the first and last 64 steps
    and all of them (the step at index t reads t earlier tokens)."""
    if length == BLOCK:
        return RANGES
    return {
        'ctx1-64': (1, 65),
        f'ctx{length - 64}-{length - 2}': (length - 64, length - 1),
        f'ctx1-{length - 2}': (1, length - 1),
    }


TOLERANCE = 1e-4
CACHE_CHUNK = 64
"""Cache buffers grow by this many positions, as staticlm's `OnnxBackend` grows them."""


def export_step(step: MixerStep, path: Path) -> None:
    batch, capacity = torch.export.Dim('batch'), torch.export.Dim('capacity')
    # Example cache buffers of 4 positions: torch.export fixes a dimension it sees as 0 or 1.
    states = [
        torch.zeros(*s.shape[:2], 4, *s.shape[3:]) if cache else s
        for s, cache in zip(step.initial_states(2), step.cache_flags, strict=True)
    ]
    bias = [torch.zeros(2, 4)] if step.has_cache else []
    names = ['input_ids', *(['past_bias'] if step.has_cache else []), *(f'state.{i}' for i in range(len(states)))]
    # The states pass as `*inputs`, so their shapes form one tuple.
    shapes = (
        {0: batch},
        (
            *([{0: batch, 1: capacity}] if step.has_cache else []),
            *({0: batch, 2: capacity} if cache else {0: batch} for cache in step.cache_flags),
        ),
    )
    with torch.no_grad():
        program = torch.onnx.export(
            step,
            (torch.zeros(2, 1, dtype=torch.long), *bias, *states),
            dynamo=True,
            opset_version=ONNX_OPSET,
            input_names=names,
            output_names=['logits', *(f'new.{i}' for i in range(len(states)))],
            dynamic_shapes=shapes,
            external_data=False,
            verbose=False,
        )
    assert program is not None
    program.save(str(path))


class MixerRunner:
    """Runs an exported `MixerStep` one token at a time, keeping its states as numpy arrays and growing its cache
    buffers by `CACHE_CHUNK` positions."""

    def __init__(self, session: ort.InferenceSession, step: MixerStep, batch_size: int) -> None:
        self.session, self.step, self.batch_size = session, step, batch_size
        self.reset()

    def reset(self) -> None:
        self.states = [s.numpy() for s in self.step.initial_states(self.batch_size)]
        self.bias = np.zeros((self.batch_size, 0), dtype=np.float32)
        self.length = 0

    def logits(self, input_ids: np.ndarray) -> np.ndarray:
        feed: dict[str, np.ndarray] = {'input_ids': input_ids}
        if self.step.has_cache:
            feed['past_bias'] = self.bias
        feed |= {f'state.{i}': s for i, s in enumerate(self.states)}
        out = self.session.run(None, feed)
        if self.step.has_cache and self.length == self.bias.shape[1]:
            self.bias = np.pad(self.bias, ((0, 0), (0, CACHE_CHUNK)), constant_values=-np.inf)
            self.states = [
                np.pad(s, ((0, 0), (0, 0), (0, CACHE_CHUNK), (0, 0))) if cache else s
                for s, cache in zip(self.states, self.step.cache_flags, strict=True)
            ]
        for i, (new, cache) in enumerate(zip(out[1:], self.step.cache_flags, strict=True)):
            if cache:
                self.states[i][:, :, self.length] = new[:, :, 0]
            else:
                self.states[i] = new
        if self.step.has_cache:
            self.bias[:, self.length] = 0
        self.length += 1
        return out[0]


def session(path: Path, threads: int) -> ort.InferenceSession:
    return ort.InferenceSession(str(path), session_options(threads), providers=['CPUExecutionProvider'])


def node_count(path: Path) -> int:
    return len(onnx.load(str(path)).graph.node)


def check(
    model: StaticLMForCausalLM, step: MixerStep, path: Path, blocks: np.ndarray, alone: bool = False
) -> tuple[float, float]:
    """Dev CE of the graph fed one token at a time, the blocks together or, with `alone`, each in a call of its own;
    and of the PyTorch model on whole blocks."""
    with torch.no_grad():
        reference = sum(model(torch.from_numpy(b[None]), labels=torch.from_numpy(b[None])).loss.item() for b in blocks)
    sess = session(path, 4)
    total = 0.0
    for rows in [b[None] for b in blocks] if alone else [blocks]:
        runner = MixerRunner(sess, step, len(rows))
        for t in range(BLOCK - 1):
            scores = torch.from_numpy(runner.logits(rows[:, t : t + 1])).double()
            target = torch.from_numpy(rows[:, t + 1])
            total += torch.nn.functional.cross_entropy(scores, target, reduction='sum').item()
    return total / (len(blocks) * (BLOCK - 1)), reference / len(blocks)


def timing_ids(tokenizer: PreTrainedTokenizerBase, texts: list[str], length: int) -> np.ndarray:
    """The first text of `length` tokens; for a length beyond a block, random ids (a step's cost does not depend on
    the tokens, and the models timed that long are random-weight ones)."""
    if length > BLOCK:
        return np.random.default_rng(0).integers(0, tokenizer.vocab_size, (1, length), dtype=np.int64)
    for text in texts:
        ids = tokenizer(text, add_special_tokens=False)['input_ids']
        if len(ids) >= length:
            return np.asarray([ids[:length]], dtype=np.int64)
    raise ValueError(f'no text holds {length} tokens')


def one_pass(runner: Any, ids: np.ndarray, staticlm_backend: bool) -> list[float]:
    """The time of each step over `ids`, decoded from the initial state (`step_time.decode_pass`)."""
    if staticlm_backend:
        return decode_pass(runner.reset, runner.logits, ids)
    return decode_pass(runner.reset, lambda tokens, _: runner.logits(tokens), ids)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('runs', nargs='+')
    parser.add_argument('--data', required=True)
    parser.add_argument('--check_blocks', type=int, default=100)
    parser.add_argument('--threads', type=int, nargs='+', default=[1, 4])
    parser.add_argument('--reps', type=int, default=3)
    parser.add_argument('--length', type=int, default=BLOCK, help='Positions decoded per timed pass.')
    parser.add_argument('--output')
    args = parser.parse_args()

    texts = pq.read_table(args.data, columns=['text']).column('text').to_pylist()
    status = 0
    rows: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as scratch:
        runners: list[tuple[str, str, int, Any, bool]] = []
        ids = None
        for index, run in enumerate(args.runs):
            name = Path(run).name
            directory = Path(scratch) / str(index)
            directory.mkdir()
            model = AutoModelForCausalLM.from_pretrained(run, dtype=torch.float32).eval()
            tokenizer = AutoTokenizer.from_pretrained(run)
            ids = timing_ids(tokenizer, texts, args.length) if ids is None else ids
            if isinstance(model.model.text_model, MixerBody):
                step = MixerStep(model).eval()
                graphs = {'float': directory / 'step.onnx', 'int8-output': directory / 'step_qint8_output.onnx'}
                export_step(step, graphs['float'])
                quantize_output(graphs['float'], graphs['int8-output'], model.config.vocab_size)
                if args.check_blocks:
                    blocks = dev_blocks(tokenizer, texts, args.check_blocks)
                    for graph, path in graphs.items():
                        onnx_ce, torch_ce = check(model, step, path, blocks, alone=graph != 'float')
                        failed = graph == 'float' and not abs(onnx_ce - torch_ce) <= TOLERANCE
                        status |= failed
                        print(f'{name}\t{graph}\tdev ce of {len(blocks)} blocks {onnx_ce:.6f}\tpytorch {torch_ce:.6f}'
                              f'\tdiff {onnx_ce - torch_ce:+.2e}' + ('\tFAIL' if failed else ''), flush=True)  # fmt: skip
                for graph, path in graphs.items():
                    for threads in args.threads:
                        runners.append((name, graph, threads, MixerRunner(session(path, threads), step, 1), False))
                    print(f'{name}\t{graph}\tnodes {node_count(path)}', flush=True)
            else:
                export_graphs(Path(run), directory, graphs=('fp32', 'int8_output'))
                for graph in ('fp32', 'int8_output'):
                    label = 'float' if graph == 'fp32' else 'int8-output'
                    path = graph_file(directory, graph)
                    for threads in args.threads:
                        runners.append((name, label, threads, OnnxBackend(session(path, threads)), True))
                    print(f'{name}\t{label}\tnodes {node_count(path)}', flush=True)
        assert ids is not None
        passes = alternate(dict(enumerate(runners)), lambda entry: one_pass(entry[3], ids, entry[4]), args.reps)
        for i, (name, graph, threads, _, _) in enumerate(runners):
            row: dict[str, Any] = {'model': name, 'graph': graph, 'threads': threads, 'length': args.length}
            row |= CONDITIONS | {'reps': args.reps}
            for label, (median, low, high) in range_medians(passes[i], ranges(args.length)).items():
                row[f'{label}_ms'] = median
                row[f'{label}_range'] = [low, high]
            rows.append(row)
            cells = '\t'.join(f'{label} {row[f"{label}_ms"]:.3f}' for label in ranges(args.length))
            print(f'{name}\t{graph}\tthreads {threads}\t{cells}', flush=True)
    if args.output:
        with open(args.output, 'a') as f:
            for row in rows:
                f.write(json.dumps(row) + '\n')
    sys.exit(status)


if __name__ == '__main__':
    main()
