"""Time P3's calls and generations on the real exported graphs (p3-design.md section 5.5, code step 8; review X2).

    PYTHONPATH=research python research/tools/p3_cpu_bench.py OUT [--sizes S2 S5] [--model NAME=DIR ...] \
        [--body llama|lfm2] [--quantize output linear] [--threads 1] [--context 256] [--blocks 4 8 16] \
        [--drafts 3] [--calls_per_block 1 2] [--prompt 64] [--new 256] [--rounds 7] [--repeats 5] [--work DIR]

Each model is a size of P1's ladder with random weights (seed 0; `--body`, Llama by default as P1's grid), or a saved
`StaticLMForCausalLM` (`--model NAME=DIR`, only read), exported with `export_onnx_model(..., scores='chosen')` and
quantized with `export_dynamic_quantized_onnx_model` for each `--quantize`, run through `OnnxBackend` (the library's
loop, not Q0's tuned one; the same loop for every system, so their ratios compare like with like). Per model, int8
setting and thread count:

- Calls after a cache of `--context` positions, each kept out of the cache (`commit=0`) so that every repeat sees the
  same cache: `ar` (one position, scored), `denoise` (a block of L, both ways, every position scored), `fused` (the
  previous block of L and the current one: the call that starts a block; the L current positions scored) and
  `verify` (k + 1 positions, causal, all scored). These are T(L) of the design measured on the graphs that run them,
  scores at the chosen positions included, beside Q0's T(L) composed from a step and a separate output layer.
- `sample` (no model): `block_sampler.sample_rows` on one row of the vocabulary.
- Generations from a prompt of `--prompt` tokens to `--new` more, sampling included, in ms per generated token:
  `gen_ar` (`ar_generate`), and `gen_bd` per L and calls per block T (`block_generate`, `Commit(calls=T)`: on random
  weights only a fixed count of calls is meaningful), by the sampled token's probability and by the largest
  probability (`gen_bdmax`: only committed positions sampled).

Every round measures each value once in a fresh random order; a value is the median of `--repeats` runs after one
untimed. Writes OUT/p3cpu.csv (`model,body,quantize,threads,what,context,positions,calls,round,ms`; `body` the
model's body type; for a call `positions` is its new positions and `calls` 1; for a generation `positions` is L and
`calls` the calls per block T, `context` the prompt, `ms` per generated token) and OUT/run.json. The tau rule is not
timed here: its calls depend on the model's confidence, so its time is composed from these calls and the calls per
sample `gen_eval sample` records.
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
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch

from staticlm import StaticLMConfig, StaticLMForCausalLM, export_dynamic_quantized_onnx_model, export_onnx_model
from staticlm.backend.onnx import OnnxBackend
from staticlm_research.block_sampler import Commit, OnnxDenoiser, ar_generate, block_generate, sample_rows
from staticlm_research.scaling import SIZE, Size

FIELDS = ['model', 'body', 'quantize', 'threads', 'what', 'context', 'positions', 'calls', 'round', 'ms']
MASK = 4
"""[MASK] of the potion tokenizer's vocabulary, for a model whose config records no `mask_token_id`."""


def llama_config(size: Size) -> dict[str, Any]:
    """P1's Llama body at `size` (`scaling.LLAMA_OVERRIDES` on `lm_llama.json`), as a model config."""
    config = size.lfm2_config()
    text = config['text_config']
    for key in ('layer_types', 'conv_L_cache', 'block_auto_adjust_ff_dim'):
        del text[key]
    text |= {'model_type': 'llama', 'intermediate_size': size.intermediate, 'attention_bias': False}
    return config


def save_model(name: str, source: str, body: str, work: Path) -> Path:
    """`work/<name>` of a saved model, `work/<name>-<body>` of a size of the ladder, saved and exported unless the
    work directory already holds it."""
    directory = work / (f'{name}-{body}' if source in SIZE else name)
    if (directory / 'model.safetensors').exists():
        return directory
    directory.mkdir(parents=True)
    if source in SIZE:
        torch.manual_seed(0)
        config = SIZE[source].lfm2_config() if body == 'lfm2' else llama_config(SIZE[source])
        StaticLMForCausalLM(StaticLMConfig(**config)).save_pretrained(directory)
    else:
        for path in Path(source).iterdir():
            if path.suffix == '.json' or path.name == 'model.safetensors':
                shutil.copy(path, directory)
    export_onnx_model(str(directory), scores='chosen')
    return directory


def bias(allowed: np.ndarray) -> np.ndarray:
    return np.where(allowed, np.float32(0), np.float32(-np.inf))[None]


def calls(backend: OnnxBackend, vocab: int, context: int, blocks: list[int], drafts: int) -> dict[tuple, Callable]:
    """The calls to time, by (what, positions), after a cache of `context` random tokens."""
    rng = np.random.default_rng(0)
    backend.reset()
    backend.score(rng.integers(5, vocab, (1, context)), np.arange(context)[None])

    def call(length: int, allowed: np.ndarray, scored: np.ndarray) -> Callable[[], object]:
        ids = rng.integers(5, vocab, (1, length))
        positions = np.arange(context, context + length)[None]
        new_bias, wanted = bias(allowed), scored[None]
        return lambda: backend.score(ids, positions, positions=wanted, new_bias=new_bias, commit=0)

    out: dict[tuple, Callable] = {('ar', 1): call(1, np.ones((1, 1), bool), np.zeros(1, np.int64))}
    for size in blocks:
        out['denoise', size] = call(size, np.ones((size, size), bool), np.arange(size))
        two = np.arange(2 * size) // size
        out['fused', size] = call(2 * size, two[None, :] <= two[:, None], np.arange(size, 2 * size))
    out['verify', drafts + 1] = call(drafts + 1, np.tri(drafts + 1, dtype=bool), np.arange(drafts + 1))
    return out


def generations(backend: OnnxBackend, args: argparse.Namespace, vocab: int, mask: int) -> dict[tuple, Callable]:
    prompt = np.random.default_rng(1).integers(5, vocab, (1, args.prompt))

    def ar() -> object:
        backend.reset()
        return ar_generate(backend.logits, prompt, args.new, np.random.default_rng(0))

    out: dict[tuple, Callable] = {('gen_ar', 1, 1): ar}
    for size in args.blocks:
        for per_block in args.calls_per_block:
            for what, by in (('gen_bd', 'sample'), ('gen_bdmax', 'max')):
                commit = Commit(calls=per_block, by=by)  # type: ignore[arg-type]

                def bd(size: int = size, commit: Commit = commit) -> object:
                    denoiser = OnnxDenoiser(backend, size)
                    return block_generate(denoiser, prompt, args.new, size, mask, commit, np.random.default_rng(0))

                out[what, size, per_block] = bd
    return out


def median_ms(fn: Callable[[], object], repeats: int) -> float:
    fn()
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        times.append(time.perf_counter() - start)
    return float(np.median(times)) * 1e3


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('out', type=Path)
    parser.add_argument('--sizes', nargs='*', default=['S2', 'S5'], choices=sorted(SIZE))
    parser.add_argument('--model', nargs='*', default=[], help='NAME=DIR of a saved model.')
    parser.add_argument('--body', choices=('llama', 'lfm2'), default='llama')
    parser.add_argument('--quantize', nargs='*', default=['output'], choices=('output', 'linear'))
    parser.add_argument('--threads', nargs='*', type=int, default=[1])
    parser.add_argument('--context', type=int, default=256)
    parser.add_argument('--blocks', nargs='*', type=int, default=[4, 8, 16])
    parser.add_argument('--drafts', type=int, default=3)
    parser.add_argument('--calls_per_block', nargs='*', type=int, default=[1, 2])
    parser.add_argument('--prompt', type=int, default=64)
    parser.add_argument('--new', type=int, default=256)
    parser.add_argument('--rounds', type=int, default=7)
    parser.add_argument('--repeats', type=int, default=5)
    parser.add_argument('--work', type=Path)
    args = parser.parse_args(argv)
    sources = {size: size for size in args.sizes} | dict(item.split('=', 1) for item in args.model)
    args.out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as scratch:
        work = args.work or Path(scratch)
        rows = []
        for name, source in sources.items():
            directory = save_model(name, source, args.body, work)
            body = StaticLMConfig.from_pretrained(str(directory)).get_text_config().model_type
            for quantize in args.quantize:
                export_dynamic_quantized_onnx_model(str(directory), layers=quantize)
                for threads in args.threads:
                    backend = OnnxBackend.from_pretrained(str(directory), quantize=quantize, num_threads=threads)
                    config = StaticLMConfig.from_pretrained(str(directory))
                    vocab, mask = config.vocab_size, getattr(config, 'mask_token_id', None) or MASK
                    logits = np.random.default_rng(2).standard_normal((1, vocab)).astype(np.float32) * 3
                    for round_ in range(args.rounds):
                        # The calls first (they share one cache), then the generations, each in a random order.
                        jobs = list(calls(backend, vocab, args.context, args.blocks, args.drafts).items())
                        random.Random(round_).shuffle(jobs)
                        for (what, positions), fn in jobs:
                            ms = median_ms(fn, args.repeats)
                            rows.append([name, body, quantize, threads, what, args.context, positions, 1, round_, ms])
                        ms = median_ms(functools.partial(sample_rows, logits, np.array([0.5])), args.repeats)
                        rows.append([name, body, quantize, threads, 'sample', 0, 1, 0, round_, ms])
                        gens = list(generations(backend, args, vocab, mask).items())
                        random.Random(round_).shuffle(gens)
                        for (what, positions, per_block), fn in gens:
                            ms = median_ms(fn, args.repeats) / args.new
                            rows.append(
                                [name, body, quantize, threads, what, args.prompt, positions, per_block, round_, ms]
                            )
    with (args.out / 'p3cpu.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(FIELDS)
        writer.writerows(rows)
    run = {
        'arguments': {
            k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items() if k not in ('out', 'work', 'model')
        },
        'machine': platform.machine(),
        'processor': platform.processor(),
        'cpus': os.cpu_count(),
        'load': os.getloadavg(),
        'python': sys.version.split()[0],
    }
    (args.out / 'run.json').write_text(json.dumps(run, indent=2) + '\n')
    return 0


if __name__ == '__main__':
    sys.exit(main())
