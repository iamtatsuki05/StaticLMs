"""Export, check and time one decode step of a `StaticLMForCausalLM` with a recurrent body (`RecurrentStep`).

    PYTHONPATH=research python research/tools/recurrent_step_onnx.py <model dir> <parquet with a 'text' column> \
        [--check_blocks 100] [--threads 1 4] [--reps 3]

`--check_blocks 0` skips step 2.

1. Exports the step (token ids and states in, next-token scores and states out, the model's own input and output
   layers) to ONNX in float32, to a temporary directory: the model directory is only read.
2. Checks it: the cross-entropy of the first `--check_blocks` blocks of 512 tokens of the data, cut as `staticlm eval`
   cuts them with `add_special_tokens: true` (`group_texts` over batches of 1,000 texts), fed one token at a time through the
   graph, against the PyTorch model on the whole blocks in float32. Exits 1 above 1e-4.
3. Makes the output layer's matrix int8 with ONNX Runtime's `quantize_dynamic` restricted to that one `MatMul` node:
   staticlm's `export_dynamic_quantized_onnx_model` exports its own graph with a key and value cache and does not
   take this one. Prints the int8 graph's cross-entropy on the same blocks, each block scored alone as a single
   request decodes: dynamic quantization scales a layer's input over the whole batch, so a row's scores would depend
   on the other rows.
4. Times the step as `staticlm_research.step_time` defines it (one call of `RecurrentRunner.logits`, the states
   passed back included): one 512-token text (the first of the data with 512 tokens, without special tokens) fed one
   token at a time from zero states, every graph and thread count in turn, in an order reversed every round, a warm-up
   round and `--reps` rounds; the median over passes of the mean step time per context range, and the range.
"""

import argparse
import sys
import tempfile
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import pyarrow.parquet as pq
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel, PreTrainedTokenizerBase

import staticlm_research  # noqa: F401 (registers the recurrent body)
from staticlm.backend.onnx import ONNX_OPSET
from staticlm_research.recurrent_body import RecurrentStep
from staticlm_research.step_time import CONDITIONS, alternate, decode_pass, range_medians, session_options

BLOCK = 512
RANGES = {'ctx1-64': (1, 65), 'ctx65-272': (65, 273), 'ctx448-510': (448, 511)}  # those of bench_step.py
TOLERANCE = 1e-4


def export(step: RecurrentStep, path: Path) -> None:
    batch = torch.export.Dim('batch')
    example = (torch.zeros(2, 1, dtype=torch.long), step.initial_states(2))
    with torch.no_grad():
        program = torch.onnx.export(
            step,
            example,
            dynamo=True,
            opset_version=ONNX_OPSET,
            input_names=['input_ids', 'states'],
            output_names=['logits', 'next_states'],
            dynamic_shapes=({0: batch}, {2: batch}),
            external_data=False,
            verbose=False,
        )
    assert program is not None
    program.save(str(path))


def quantize_output(float_path: Path, path: Path, vocab_size: int) -> None:
    """Quantize the one MatMul whose weight has `vocab_size` columns: the output layer, here `learned` only."""
    graph = onnx.load(float_path).graph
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
    quantized = onnx.load(path).graph
    int8 = [tuple(t.dims) for t in quantized.initializer if t.data_type == onnx.TensorProto.INT8 and len(t.dims) == 2]
    if len(int8) != 1 or vocab_size not in int8[0]:
        raise ValueError(f'the quantizer made these matrices int8: {int8}')
    print(f'quantized node {output[0]}, int8 matrix {int8[0]}')


def dev_blocks(tokenizer: PreTrainedTokenizerBase, texts: list[str], count: int) -> np.ndarray:
    # As staticlm eval with add_special_tokens true: the non-empty texts tokenized; the ids of each batch of 1,000
    # tokenized texts concatenated and cut into blocks, without the batch's last partial block (group_texts).
    rows = tokenizer([t for t in texts if t.strip()], add_special_tokens=True, return_attention_mask=False)
    ids = rows['input_ids']
    blocks: list[np.ndarray] = []
    for start in range(0, len(ids), 1000):
        tokens = np.concatenate([np.asarray(row, dtype=np.int64) for row in ids[start : start + 1000]])
        blocks += list(tokens[: len(tokens) // BLOCK * BLOCK].reshape(-1, BLOCK))
        if len(blocks) >= count:
            return np.stack(blocks[:count])
    raise ValueError(f'the data has only {len(blocks)} blocks of {BLOCK}')


def session(path: Path, threads: int) -> ort.InferenceSession:
    return ort.InferenceSession(str(path), session_options(threads), providers=['CPUExecutionProvider'])


class RecurrentRunner:
    """Runs the exported step one token at a time, passing its states back."""

    def __init__(self, session: ort.InferenceSession, initial: np.ndarray) -> None:
        self.session, self.initial = session, initial
        self.reset()

    def reset(self) -> None:
        self.states = self.initial

    def logits(self, input_ids: np.ndarray, position_ids: np.ndarray | None = None) -> np.ndarray:
        scores, self.states = self.session.run(None, {'input_ids': input_ids, 'states': self.states})
        return scores


def onnx_ce(sess: ort.InferenceSession, blocks: np.ndarray, states: np.ndarray) -> float:
    total = 0.0
    for t in range(BLOCK - 1):
        logits, states = sess.run(None, {'input_ids': blocks[:, t : t + 1], 'states': states})
        logits = torch.from_numpy(logits).double()
        total += torch.nn.functional.cross_entropy(logits, torch.from_numpy(blocks[:, t + 1]), reduction='sum').item()
    return total / (len(blocks) * (BLOCK - 1))


def check(model: PreTrainedModel, step: RecurrentStep, blocks: np.ndarray, graphs: dict[str, Path]) -> int:
    """Print the dev CE of each graph beside the PyTorch model's; return 1 if the float graph is off by more than
    `TOLERANCE`."""
    with torch.no_grad():
        reference = sum(model(torch.from_numpy(b[None]), labels=torch.from_numpy(b[None])).loss.item() for b in blocks)
    reference /= len(blocks)
    status = 0
    for name, path in graphs.items():
        sess = session(path, 4)
        if name == 'float':
            ce = onnx_ce(sess, blocks, step.initial_states(len(blocks)).numpy())
        else:  # each block alone, as a single request decodes (dynamic quantization mixes the rows of a batch)
            ce = float(np.mean([onnx_ce(sess, b[None], step.initial_states(1).numpy()) for b in blocks]))
        line = f'{name}\tdev ce of {len(blocks)} blocks {ce:.6f}\tpytorch {reference:.6f}\tdiff {ce - reference:+.2e}'
        if name == 'float' and abs(ce - reference) > TOLERANCE:
            line += f'\tFAIL (tolerance {TOLERANCE})'
            status = 1
        print(line, flush=True)
    return status


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('model')
    parser.add_argument('data')
    parser.add_argument('--check_blocks', type=int, default=100)
    parser.add_argument('--threads', type=int, nargs='+', default=[1, 4])
    parser.add_argument('--reps', type=int, default=3)
    args = parser.parse_args()

    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32).eval()
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    step = RecurrentStep(model).eval()
    texts = pq.read_table(args.data, columns=['text']).column('text').to_pylist()

    status = 0
    with tempfile.TemporaryDirectory() as directory:
        float_path, int8_path = Path(directory) / 'step.onnx', Path(directory) / 'step_qint8_output.onnx'
        export(step, float_path)
        quantize_output(float_path, int8_path, model.config.vocab_size)
        graphs = {'float': float_path, 'int8-output': int8_path}
        if args.check_blocks:
            status = check(model, step, dev_blocks(tokenizer, texts, args.check_blocks), graphs)
        row = next(
            ids[:BLOCK]
            for ids in (tokenizer(t, add_special_tokens=False)['input_ids'] for t in texts)
            if len(ids) >= BLOCK
        )
        ids = np.array([row], dtype=np.int64)
        initial = step.initial_states(1).numpy()
        runners = {
            (name, threads): RecurrentRunner(session(path, threads), initial)
            for name, path in graphs.items()
            for threads in args.threads
        }
        print(f'step time: {CONDITIONS | {"reps": args.reps}}', flush=True)
        passes = alternate(runners, lambda runner: decode_pass(runner.reset, runner.logits, ids), args.reps)
        for (name, threads), timed in passes.items():
            for label, (median, low, high) in range_medians(timed, RANGES).items():
                print(
                    f'{name}\tthreads {threads}\tcontext {label.removeprefix("ctx")}\tstep ms median {median:.3f}'
                    f'\trange {low:.3f}-{high:.3f}',
                    flush=True,
                )
    sys.exit(status)


if __name__ == '__main__':
    main()
