"""Check that the exported decode step of a saved `StaticLMForCausalLM` is the model.

    python research/tools/check_onnx_step.py <model dir> <parquet with a 'text' column> \
        [--blocks 100] [--prompts 1 16 128 448] [--new_tokens 32]

The model's weights, config and tokenizer are copied to a temporary directory and exported there
(`export_onnx_model`, then `export_dynamic_quantized_onnx_model(layers='output')`), so the model directory is only read.

1. Greedy tokens: for each prompt length, the first text of the data with enough tokens, cut to that length, is
   continued by `--new_tokens` tokens with `StaticLMGenerator` on the torch and the onnx backend (float graph). The
   tokens must be identical.
2. Cross-entropy of the first `--blocks` blocks of 512 tokens, cut as `staticlm eval` cuts them with
   `add_special_tokens: true` (`group_texts` over batches of 1,000 texts): the PyTorch model on whole blocks in
   float32, and each graph fed one token at a time from an empty cache, the int8 graph one block at a time as a
   single request decodes (dynamic quantization scales a layer's input over the whole batch). The float graph must be
   within 1e-4.

Exits 1 when a check fails.
"""

import argparse
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from transformers import AutoTokenizer, PreTrainedTokenizerBase

from staticlm import StaticLMForCausalLM, StaticLMGenerator, export_dynamic_quantized_onnx_model, export_onnx_model
from staticlm.backend.onnx import OnnxBackend, QuantizedLayers

BLOCK = 512
TOLERANCE = 1e-4


def dev_blocks(tokenizer: PreTrainedTokenizerBase, texts: list[str], count: int) -> np.ndarray:
    # As staticlm eval with add_special_tokens true: the non-empty texts tokenized; the ids of each batch of 1,000
    # tokenized texts concatenated and cut into blocks, without the batch's last partial block (group_texts).
    ids = tokenizer([t for t in texts if t.strip()], add_special_tokens=True, return_attention_mask=False)['input_ids']
    blocks: list[np.ndarray] = []
    for start in range(0, len(ids), 1000):
        tokens = np.concatenate([np.asarray(row, dtype=np.int64) for row in ids[start : start + 1000]])
        blocks += list(tokens[: len(tokens) // BLOCK * BLOCK].reshape(-1, BLOCK))
        if len(blocks) >= count:
            return np.stack(blocks[:count])
    raise ValueError(f'the data has only {len(blocks)} blocks of {BLOCK}')


def onnx_ce(backend: OnnxBackend, blocks: np.ndarray) -> float:
    backend.reset()
    total = 0.0
    for t in range(BLOCK - 1):
        logits = torch.from_numpy(backend.logits(blocks[:, t : t + 1], np.full((len(blocks), 1), t, dtype=np.int64)))
        total += torch.nn.functional.cross_entropy(
            logits.double(), torch.from_numpy(blocks[:, t + 1]), reduction='sum'
        ).item()
    return total / (len(blocks) * (BLOCK - 1))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('model')
    parser.add_argument('data')
    parser.add_argument('--blocks', type=int, default=100)
    parser.add_argument('--prompts', type=int, nargs='+', default=[1, 16, 128, 448])
    parser.add_argument('--new_tokens', type=int, default=32)
    args = parser.parse_args()
    status = 0
    with tempfile.TemporaryDirectory() as directory:
        for path in Path(args.model).iterdir():
            if path.suffix == '.json' or path.name == 'model.safetensors':
                shutil.copy(path, directory)
        export_onnx_model(directory)
        export_dynamic_quantized_onnx_model(directory, layers='output')
        tokenizer = AutoTokenizer.from_pretrained(directory)
        texts = pq.read_table(args.data, columns=['text']).column('text').to_pylist()
        model = StaticLMForCausalLM.from_pretrained(directory).float().eval()
        generators = {
            backend: StaticLMGenerator.from_pretrained(directory, backend=backend) for backend in ('torch', 'onnx')
        }

        longest = max(args.prompts)
        row = next(ids for ids in (tokenizer(t, add_special_tokens=False)['input_ids'] for t in texts)
                   if len(ids) >= longest)  # fmt: skip
        for length in args.prompts:
            ids = np.asarray([row[:length]], dtype=np.int64)
            tokens = {name: g.generate(ids, max_new_tokens=args.new_tokens) for name, g in generators.items()}
            same = np.array_equal(tokens['torch'], tokens['onnx'])
            status |= not same
            print(
                f'greedy\tprompt {length}\tnew {args.new_tokens}\t{"identical" if same else "DIFFERENT"}', flush=True
            )

        blocks = dev_blocks(tokenizer, texts, args.blocks)
        with torch.no_grad():
            reference = np.mean(
                [model(torch.from_numpy(b[None]), labels=torch.from_numpy(b[None])).loss.item() for b in blocks]
            )
        graphs: tuple[tuple[str, QuantizedLayers | None], ...] = (('float', None), ('int8-output', 'output'))
        for name, quantize in graphs:
            backend = OnnxBackend.from_pretrained(directory, quantize=quantize)
            ce = (
                onnx_ce(backend, blocks)
                if quantize is None
                else float(np.mean([onnx_ce(backend, b[None]) for b in blocks]))
            )
            line = (
                f'{name}\tdev ce of {len(blocks)} blocks {ce:.6f}\tpytorch {reference:.6f}\tdiff {ce - reference:+.2e}'
            )
            if name == 'float' and not abs(ce - reference) <= TOLERANCE:
                line += f'\tFAIL (tolerance {TOLERANCE})'
                status = 1
            print(line, flush=True)
    sys.exit(status)


if __name__ == '__main__':
    main()
