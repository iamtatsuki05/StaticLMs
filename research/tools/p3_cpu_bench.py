"""Time P3's calls and generations on the real exported graphs (p3-design.md section 5.5, code step 8; review X2).

    PYTHONPATH=research python research/tools/p3_cpu_bench.py OUT [--sizes S2 S5] [--model NAME=DIR ...] \
        [--body llama|lfm2] [--quantize output linear] [--threads 1] [--context 256] [--blocks 4 8 16] \
        [--drafts 3] [--calls_per_block 1 2] [--prompt 64] [--new 256] [--rounds 7] [--repeats 5] [--work DIR] \
        [--batch 1 4 16 64]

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

`--batch` (review item S_max of `p1-arch-exploration-4.md`) times the same at each number of sequences B, decoded in
lockstep: every call carries B rows of equal length, so no row is padded, and a generation continues B prompts at
once (`gen_ar` and `gen_bd`; `gen_bdmax` is left out). Sequence b draws its prompt and its random numbers as it would
alone, so on a float32 graph each row decodes the tokens it decodes alone; with int8 layers ONNX Runtime quantizes
the activations of the whole batch with one scale, so rows can differ. Writes OUT/p3batch.csv (the columns of
p3cpu.csv and `batch`, `tokens_per_s`) instead of p3cpu.csv: `ms` is a call's time with B rows, the sampler's on B
rows, or for a generation the time per generated token of one sequence (all B advance together), and `tokens_per_s`
the tokens a generation produces per second over all B sequences (B x 1000 / ms; empty for a call and the sampler).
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

from staticlms import StaticLMConfig, StaticLMForCausalLM, export_dynamic_quantized_onnx_model, export_onnx_model
from staticlms.backend.onnx import OnnxBackend
from staticlms_research import input_variants
from staticlms_research.block_sampler import Commit, OnnxDenoiser, ar_generate, block_generate, sample_rows
from staticlms_research.scaling import SIZE, Size

FIELDS = ['model', 'body', 'quantize', 'threads', 'what', 'context', 'positions', 'calls', 'round', 'ms']
BATCH_FIELDS = [*FIELDS[:-2], 'batch', 'round', 'ms', 'tokens_per_s']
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


class RowStreams:
    """One random stream per sequence, drawn as a `numpy.random.Generator` of its own would draw it: `random((B,
    ...))` stacks each stream's `random((...))`. Sequence 0 is `default_rng(0)`, as one sequence alone draws."""

    def __init__(self, rows: int) -> None:
        self.streams = [np.random.default_rng(0 if row == 0 else (0, row)) for row in range(rows)]

    def random(self, shape: tuple[int, ...]) -> np.ndarray:
        assert shape[0] == len(self.streams)
        return np.stack([stream.random(shape[1:]) for stream in self.streams])


def calls(
    backend: OnnxBackend, vocab: int, context: int, blocks: list[int], drafts: int, batch: int = 1
) -> dict[tuple, Callable]:
    """The calls to time, by (what, positions), after a cache of `context` random tokens in each of `batch` rows."""
    rng = np.random.default_rng(0)
    backend.reset()
    backend.score(rng.integers(5, vocab, (batch, context)), np.tile(np.arange(context), (batch, 1)))

    def call(length: int, allowed: np.ndarray, scored: np.ndarray) -> Callable[[], object]:
        ids = rng.integers(5, vocab, (batch, length))
        positions = np.tile(np.arange(context, context + length), (batch, 1))
        new_bias, wanted = np.repeat(bias(allowed), batch, axis=0), np.tile(scored, (batch, 1))
        return lambda: backend.score(ids, positions, positions=wanted, new_bias=new_bias, commit=0)

    out: dict[tuple, Callable] = {('ar', 1): call(1, np.ones((1, 1), bool), np.zeros(1, np.int64))}
    for size in blocks:
        out['denoise', size] = call(size, np.ones((size, size), bool), np.arange(size))
        two = np.arange(2 * size) // size
        out['fused', size] = call(2 * size, two[None, :] <= two[:, None], np.arange(size, 2 * size))
    out['verify', drafts + 1] = call(drafts + 1, np.tri(drafts + 1, dtype=bool), np.arange(drafts + 1))
    return out


def generations(
    backend: OnnxBackend, args: argparse.Namespace, vocab: int, mask: int, batch: int | None = None
) -> dict[tuple, Callable]:
    """The generations to time, by (what, L, calls per block); one sequence, or `batch` in lockstep."""
    # Row b of the prompts is what sequence b draws alone: the generator fills the rows in order.
    prompt = np.random.default_rng(1).integers(5, vocab, (batch or 1, args.prompt))
    rules = (('gen_bd', 'sample'),) if batch else (('gen_bd', 'sample'), ('gen_bdmax', 'max'))

    def ar() -> object:
        backend.reset()
        return ar_generate(backend.logits, prompt, args.new, RowStreams(len(prompt)))  # type: ignore[arg-type]

    out: dict[tuple, Callable] = {('gen_ar', 1, 1): ar}
    for size in args.blocks:
        for per_block in args.calls_per_block:
            for what, by in rules:
                commit = Commit(calls=per_block, by=by)  # type: ignore[arg-type]

                def bd(size: int = size, commit: Commit = commit) -> object:
                    denoiser = OnnxDenoiser(backend, size)
                    streams: Any = RowStreams(len(prompt))  # a Generator to block_generate
                    return block_generate(denoiser, prompt, args.new, size, mask, commit, streams)

                out[what, size, per_block] = bd
    return out


def measure_round(
    backend: OnnxBackend, args: argparse.Namespace, vocab: int, mask: int, key: list, round_: int
) -> list[list]:
    """One round: per number of sequences (in a random order) the calls, which share one cache, in a random order and
    the sampler; then every generation of every number of sequences in a random order. Rows of p3cpu.csv, or with
    `--batch` of p3batch.csv."""
    batched = bool(args.batch)
    batches = list(args.batch or [1])
    random.Random(round_).shuffle(batches)

    def row(what: str, context: int, positions: int, per_block: int, batch: int, ms: float, made: bool) -> list:
        if not batched:
            return [*key, what, context, positions, per_block, round_, ms]
        return [*key, what, context, positions, per_block, batch, round_, ms, batch * 1000 / ms if made else '']

    rows, gens = [], []
    logits = np.random.default_rng(2).standard_normal((1, vocab)).astype(np.float32) * 3
    for batch in batches:
        jobs = list(calls(backend, vocab, args.context, args.blocks, args.drafts, batch).items())
        random.Random(round_).shuffle(jobs)
        for (what, positions), fn in jobs:
            rows.append(row(what, args.context, positions, 1, batch, median_ms(fn, args.repeats), False))
        sample = functools.partial(sample_rows, np.repeat(logits, batch, axis=0), np.full(batch, 0.5))
        rows.append(row('sample', 0, 1, 0, batch, median_ms(sample, args.repeats), False))
        made = generations(backend, args, vocab, mask, batch if batched else None).items()
        gens += [(batch, what_key, fn) for what_key, fn in made]
    order = list(range(len(gens)))
    random.Random(round_).shuffle(order)
    for i in order:
        batch, (what, positions, per_block), fn = gens[i]
        ms = median_ms(fn, args.repeats) / args.new
        rows.append(row(what, args.prompt, positions, per_block, batch, ms, True))
    return rows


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
    parser.add_argument('--batch', nargs='+', type=int, help='Sequences decoded at once; writes p3batch.csv.')
    args = parser.parse_args(argv)
    input_variants.register()
    if args.batch and (min(args.batch) < 1 or len(set(args.batch)) != len(args.batch)):
        parser.error(f'--batch takes distinct positive numbers, not {args.batch}')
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
                    key = [name, body, quantize, threads]
                    for round_ in range(args.rounds):
                        rows += measure_round(backend, args, vocab, mask, key, round_)
    fields = BATCH_FIELDS if args.batch else FIELDS
    with (args.out / ('p3batch.csv' if args.batch else 'p3cpu.csv')).open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(fields)
        writer.writerows(rows)
    run = {
        'arguments': {
            k: str(v) if isinstance(v, Path) else v
            for k, v in vars(args).items()
            if k not in ('out', 'work', 'model') and (k != 'batch' or v)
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
