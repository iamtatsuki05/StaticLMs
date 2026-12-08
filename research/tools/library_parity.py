"""Check that staticlms' own CPU path for an RWKV-7 model (`StaticLMGenerator` with `backend='onnx'`) picks the greedy
tokens of PyTorch and of the research tool `cpu_speed.py`, and runs as fast per token as that tool.

    git clone https://github.com/iamtatsuki05/StaticLMs.git && cd staticlms && uv sync --extra onnx
    PYTHONPATH=research:research/tools uv run python research/tools/library_parity.py MODEL_DIR --data DEV.parquet \
        [--quantize output] [--prompt 128] [--tokens 256] [--reps 5] [--threads 1] [--out parity.json]

The research tool lives in the repository's `research/`, which the wheel leaves out, hence the clone.

MODEL_DIR is a saved `StaticLMForCausalLM` with an RWKV-7 body (`mixer_body`) and its tokenizer. The script

1. exports it with the library (`export_onnx_model`, and `export_dynamic_quantized_onnx_model(layers='output')`
   with `--quantize output`) unless `MODEL_DIR/onnx/` already holds those graphs, and builds the research tool's
   graphs of the same model under `MODEL_DIR/research_onnx/` (the one-token step of `mixer_step_onnx`, the body-step
   and chunk graphs, the output layer quantized as `cpu_speed.py build` quantizes it), again when
   `model.safetensors` has changed since;
2. takes the first `--prompt` tokens of the first block of `--data` (the text column, tokenized with the special
   tokens, as `staticlms eval` cuts blocks) and generates `--tokens` tokens greedily, stopped only by the count, with
   the library's generator on the `onnx` backend, with the research tool's `RecurrentRunner`, and once with the
   library's `torch` backend (`share_of_tokens_as_torch`: 1.0 in float32);
3. times the two ONNX sides in turn, the order reversed every round, after one untimed round, in one process with
   `--threads` ONNX Runtime threads each, and prints one JSON line: milliseconds per new token (prompt included) per
   side, median, smallest and largest of `--reps`; the median of the per-round ratios library / research; whether
   the tokens of every side and round are equal; and whether the library's session runs int8 graphs. A busy machine
   moves both sides alike; read the range.
"""

import argparse
import json
import os
import statistics
import time
from pathlib import Path
from typing import Any

import numpy as np


def parse() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('model', type=Path)
    parser.add_argument('--data', required=True, help='a parquet file with a text column')
    parser.add_argument('--quantize', choices=['output'], help='the int8 output layer (default: float32)')
    parser.add_argument('--prompt', type=int, default=128)
    parser.add_argument('--tokens', type=int, default=256)
    parser.add_argument('--reps', type=int, default=5)
    parser.add_argument('--threads', type=int, default=1)
    parser.add_argument('--out', type=Path, help='also write the JSON line here')
    return parser.parse_args()


def research_runner(model_dir: Path, quantize: str | None, threads: int) -> Any:
    """The research tool's graphs of the model (built when missing or stale) in its `RecurrentRunner`."""
    import torch
    from cpu_speed import CHUNK_CALLS, RecurrentRunner
    from mixer_step_onnx import export_step

    from staticlms import StaticLMForCausalLM
    from staticlms.backend.recurrent_onnx import export_graph
    from staticlms.models.mixer_body import MixerStep
    from staticlms.static_table import file_sha256
    from staticlms_research.onnx_step import ort_session, quantize_output_onnx

    directory = model_dir / 'research_onnx'
    kinds = {'step': 'step', 'body': 'body_step', **{f'chunk{n}': f'chunk_{n}' for n in CHUNK_CALLS}}
    source = file_sha256(model_dir / 'model.safetensors')
    built = directory / 'model.safetensors.sha256'
    if not (built.exists() and built.read_text() == source):
        directory.mkdir(exist_ok=True)
        model = StaticLMForCausalLM.from_pretrained(model_dir, dtype=torch.float32).eval()
        for kind, graph in kinds.items():
            path = directory / f'{kind}_float.onnx'
            if kind == 'step':
                export_step(MixerStep(model).eval(), path)
            else:
                export_graph(model, graph, path)
            if kind != 'body':
                node, shape = quantize_output_onnx(
                    path, directory / f'{kind}_int8-output.onnx', model.config.vocab_size
                )
                print(f'quantized node {node}, int8 matrix {shape}')
        built.write_text(source)

    def session(kind: str) -> Any:
        precision = 'int8-output' if quantize == 'output' and kind != 'body' else 'float'
        return ort_session(directory / f'{kind}_{precision}.onnx', threads)

    chunks = {n: session(f'chunk{n}') for n in CHUNK_CALLS}
    return RecurrentRunner(session('step'), chunks, session('body'))


def first_block_prompt(data: str, model_dir: Path, length: int) -> np.ndarray:
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    ids: list[int] = []
    for text in pq.read_table(data, columns=['text']).column('text').to_pylist():
        if isinstance(text, str) and text.strip():
            ids += tokenizer(text, add_special_tokens=True)['input_ids']
        if len(ids) >= length:
            return np.asarray([ids[:length]], dtype=np.int64)
    raise ValueError(f'the data holds fewer than {length} tokens')


def main() -> None:
    args = parse()
    import sys

    for root in (
        Path(__file__).resolve().parent,
        Path(__file__).resolve().parents[1],
        Path(__file__).resolve().parents[2] / 'src',
    ):
        if root.is_dir() and str(root) not in sys.path:
            sys.path.insert(0, str(root))

    from cpu_speed import generate

    from staticlms import StaticLMGenerator, export_dynamic_quantized_onnx_model, export_onnx_model
    from staticlms.backend.onnx import QUANTIZED_FROM_KEY, _weights_sha256
    from staticlms_research import input_variants

    input_variants.register()

    config_path = args.model / 'onnx' / 'export_config.json'
    export_config = json.loads(config_path.read_text()) if config_path.exists() else {}
    recorded = export_config.get('sha256', {})
    stale = bool(export_config) and export_config.get('weights_sha256') != _weights_sha256(str(args.model), None, None)
    if stale or 'weights.bin' not in recorded:
        export_onnx_model(str(args.model))
    if args.quantize and (stale or 'weights_qint8_output.bin' not in recorded):
        export_dynamic_quantized_onnx_model(str(args.model), layers=args.quantize)

    prompt = first_block_prompt(args.data, args.model, args.prompt)
    kwargs: dict[str, Any] = {'num_threads': args.threads} | ({'quantize': args.quantize} if args.quantize else {})
    library = StaticLMGenerator.from_pretrained(str(args.model), backend='onnx', model_kwargs=kwargs)
    backend: Any = library.backend
    step_metadata = backend.sessions['step'].get_modelmeta().custom_metadata_map
    runner = research_runner(args.model, args.quantize, args.threads)
    torch_tokens = (
        StaticLMGenerator.from_pretrained(str(args.model))
        .generate(prompt, max_new_tokens=args.tokens, do_sample=False, eos_token_id=[])[0, args.prompt :]
        .tolist()
    )

    def run_library() -> tuple[float, list[int]]:
        start = time.perf_counter()
        out = library.generate(prompt, max_new_tokens=args.tokens, do_sample=False, eos_token_id=[])
        return time.perf_counter() - start, out[0, args.prompt :].tolist()

    def run_research() -> tuple[float, list[int]]:
        _, seconds, tokens = generate(runner, prompt, args.tokens)
        return seconds, tokens

    sides = {'library': run_library, 'research': run_research}
    times: dict[str, list[float]] = {side: [] for side in sides}
    tokens: dict[str, set[tuple[int, ...]]] = {side: set() for side in sides}
    for round_ in range(args.reps + 1):
        for side in sides if round_ % 2 == 0 else reversed(sides):
            seconds, picked = sides[side]()
            tokens[side].add(tuple(picked))
            if round_:
                times[side].append(1000 * seconds / args.tokens)
    ratios = [lib / res for lib, res in zip(times['library'], times['research'], strict=True)]
    result = {
        'model': args.model.name,
        'precision': 'int8-output' if args.quantize else 'float32',
        'threads': args.threads,
        'prompt': args.prompt,
        'tokens': args.tokens,
        'reps': args.reps,
        'ms_per_token': {side: [statistics.median(v), min(v), max(v)] for side, v in times.items()},
        'library_over_research_median': statistics.median(ratios),
        'library_over_research_range': [min(ratios), max(ratios)],
        'library_runs_int8': QUANTIZED_FROM_KEY in step_metadata,
        'same_tokens_onnx_sides': len(tokens['library'] | tokens['research']) == 1,
        # float32 picks PyTorch's tokens; the int8 output layer may part from them where two scores are close.
        'share_of_tokens_as_torch': float(np.mean(np.array(next(iter(tokens['library']))) == np.array(torch_tokens))),
        'load_1min_end': os.getloadavg()[0],
    }
    line = json.dumps(result)
    print(line)
    if args.out is not None:
        args.out.write_text(line + '\n')


if __name__ == '__main__':
    main()
