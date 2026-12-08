"""Time a training step of StaticLM models on one GPU, side by side: forward, backward and an AdamW update of a
batch of 128 x 512 random tokens (`--batch`, `--block`), bf16 autocast, the model under torch.compile (unless
`--no_compile`), the loss asked for without the logits, as the grid's runs train.

    PYTHONPATH=research python research/tools/train_step_time.py NAME=CONFIG[:OVERRIDES] [...] \
        [--inputs static_small learned] [--warmup 30] [--steps 100] [--batch 128] [--block 512] [--no_compile] \
        [--output times.jsonl]

`CONFIG` is a StaticLM model config (JSON), `OVERRIDES` its `text_config` overrides as `key=value,...` (the
grid's `--text_config_overrides`). Each model is built once per input layer of `--inputs` (StaticLM's and the
twin's), with a random frozen table of the run's shape (29,528 x 256): the step's cost does not depend on the
table's values. Prints, per model and input, the median and the range of the step time over `--steps` steps after
`--warmup` steps (compilation included in those), the first step's time (with compilation, the compile time
within a step), and the peak memory of the timed steps alone; a model whose step does not fit gets a row with
`oom`. The batch is one micro-batch of 128, as the grid trains S0-S3 (S4-S7 accumulate two of 64 there).
"""

import argparse
import json
import statistics
import time
from pathlib import Path

import torch
from transformers import AutoConfig

import staticlms_research  # noqa: F401 (registers the research bodies)
from staticlms import StaticLMForCausalLM
from staticlms_research import input_variants

VOCAB, STATIC_DIM, BATCH, BLOCK = 29528, 256, 128, 512


def parse_value(text: str) -> object:
    for cast in (int, float):
        try:
            return cast(text)
        except ValueError:
            pass
    return text


def build(config_path: str, overrides: str, input_embedding: str) -> StaticLMForCausalLM:
    config = AutoConfig.from_pretrained(config_path)
    config.input_embedding = input_embedding
    text_config = config.get_text_config()
    for item in filter(None, overrides.split(',')):
        key, value = item.split('=', 1)
        setattr(text_config, key, parse_value(value))
    return StaticLMForCausalLM(config, torch.randn(VOCAB, STATIC_DIM))


def time_steps(
    model: StaticLMForCausalLM,
    warmup: int,
    steps: int,
    batch: int = BATCH,
    block: int = BLOCK,
    device: str = 'cuda',
    compiled: bool = True,
) -> tuple[list[float], float, float]:
    """The times of the `steps` steps after `warmup`, the peak memory of those steps alone (torch.compile's work in
    the first steps is not a training step's), and the time of the first step."""
    module: torch.nn.Module = model  # transformers' wrapper of `to` types its arguments oddly
    module.to(device)
    model.train()
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3, fused=True)
    run = torch.compile(model) if compiled else model
    ids = torch.randint(0, VOCAB, (batch, block), device=device)
    times, first = [], 0.0
    for step in range(warmup + steps):
        torch.cuda.synchronize()
        if step == warmup:
            torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        with torch.autocast(device, dtype=torch.bfloat16):
            loss = run(ids, labels=ids, return_logits=False).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        if step == 0:
            first = time.perf_counter() - start
        if step >= warmup:
            times.append(time.perf_counter() - start)
    return times, torch.cuda.max_memory_allocated() / 2**30, first


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('models', nargs='+', help='NAME=CONFIG[:OVERRIDES]')
    parser.add_argument('--inputs', nargs='+', default=['static_small', 'learned'])
    parser.add_argument('--warmup', type=int, default=30)
    parser.add_argument('--steps', type=int, default=100)
    parser.add_argument('--batch', type=int, default=BATCH)
    parser.add_argument('--block', type=int, default=BLOCK)
    parser.add_argument('--no_compile', action='store_true')
    parser.add_argument('--output')
    args = parser.parse_args()
    input_variants.register()
    device = torch.cuda.get_device_name()
    rows = []
    for spec in args.models:
        name, _, rest = spec.partition('=')
        config_path, _, overrides = rest.partition(':')
        for input_embedding in args.inputs:
            torch.manual_seed(0)
            model = build(config_path, overrides, input_embedding)
            row: dict[str, object] = {
                'model': name,
                'input': input_embedding,
                'device': device,
                'batch': args.batch,
                'block': args.block,
                'compiled': not args.no_compile,
                'trainable': sum(p.numel() for p in model.parameters() if p.requires_grad),
            }
            try:
                times, peak, first = time_steps(
                    model, args.warmup, args.steps, args.batch, args.block, compiled=not args.no_compile
                )
                row |= {
                    'step_ms_median': 1000 * statistics.median(times),
                    'step_ms_range': [1000 * min(times), 1000 * max(times)],
                    'first_step_s': first,
                    'peak_gib': peak,
                }
            except torch.OutOfMemoryError as error:
                row['oom'] = str(error).splitlines()[0][:200]
            rows.append(row)
            print(json.dumps(row), flush=True)
            del model
            torch._dynamo.reset()
            torch.cuda.empty_cache()
    if args.output:
        with Path(args.output).open('a') as f:
            f.writelines(json.dumps(row) + '\n' for row in rows)


if __name__ == '__main__':
    main()
