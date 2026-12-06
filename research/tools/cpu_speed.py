"""Generation speed on a CPU of StaticLM (RWKV-7 body over the frozen static table and a learned linear map), the
ordinary RWKV-7 model (a learned input table) and the Llama-type Transformer of the same width and depth (a learned
input table, a key-value cache), at the sizes of paper 1, all exported to ONNX and run by ONNX Runtime alike.

    PYTHONPATH=src:research:research/tools python research/tools/cpu_speed.py build ROOT --size S2 \
        --template staticlm=RUN --template rwkv7=RUN --template llama=RUN --tokenizer DIR \
        [--trained staticlm=RUN ...] [--random_twin staticlm] --data DEV.parquet
    ... cpu_speed.py time ROOT --size S2 --threads 4 [--reps 5] --data DEV.parquet
    ... cpu_speed.py memory ROOT --size S2 --data DEV.parquet
    ... cpu_speed.py report ROOT

`build` writes `ROOT/models/<model>_<size>/`: the model (a trained run's weights where `--trained` names one, else
random weights, seed 0, of the template run's config at this size; StaticLM keeps the template's frozen table), its
graphs (`GRAPHS`, the float graph and ONNX Runtime's dynamic int8 quantization of the output layer or of every linear
layer, per tensor, as `staticlm.export_dynamic_quantized_onnx_model` makes them) and `info.json` (trained and stored
parameters, multiply-adds per token by position, file sizes, the checks of the graphs). The Llama graphs are
staticlm's own export (`export_onnx_model`: a key-value cache, a prompt read in one call). The RWKV-7 graphs are the
one-token step of `mixer_step_onnx`, the same step without the output layer (`mixer_body_step`), and chunk steps
(`MixerChunk`) that read `CHUNK_CALLS` prompt tokens per call in the chunked form of the recurrence. Mode `step` reads a
prompt one token at a time through the body step and scores only its last token (as the Transformer's prompt call
scores only its last); mode `chunk` reads it by chunks first, so that the recurrent body is also offered a way to read
a prompt faster than one token at a time; the two are reported as rows of their own. Generation is one token at a time
through the step graph in both.

`time` runs, in one process whose CPU affinity must hold exactly `--threads` CPUs (the job pins it), sessions of
`--threads` intra-op threads, and per model, graph and mode one round = (1) a decode pass: `CONTEXT` random ids fed one
at a time from the empty state, each step timed as the call and the argmax over its scores (`step` and `token`
seconds); (2) each prompt of `PROMPTS` tokens (the first dev block of `CONTEXT` tokens, as `staticlm eval` cuts it)
read from the empty state and its first token chosen (time to the first token); (3) on the `int8-output` graph,
greedy generation of each `(P, G)` of `GENERATIONS` from that prompt, stopped only by the count. Rounds run every
entry in turn, the order reversed every round, a warm-up round and `--reps` timed rounds (`step_time.alternate`). It
refuses to time when the 1-minute load average exceeds `--load_limit` at the start, and records the load at the start
and the end, the CPU model, the affinity and the versions. Raw times go to `ROOT/raw/<size>_t<threads>.jsonl`.

`memory` runs `staticlm_research.ort_probe` on each graph in a process of its own (onnxruntime and numpy only, one
thread): peak resident memory after decoding the dev block of `CONTEXT` tokens one at a time. `report` reads the raw
files and writes the tables under `ROOT/report/` (see `report`).
"""

import argparse
import json
import os
import platform
import shutil
import statistics
import subprocess
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol

import numpy as np

CONTEXT = 2048
"""Tokens of the longest prompt plus generation: the context the models were trained at."""
SIZES = {'S0': (128, 2), 'S2': (256, 4), 'S4': (384, 6), 'S5': (512, 8), 'S7': (768, 12)}
MODELS = {'staticlm': ('rwkv7', 'static'), 'rwkv7': ('rwkv7', 'learned'), 'llama': ('llama', 'learned')}
"""Per model: body and input layer. StaticLM; the ordinary RWKV-7 model; the Llama-type Transformer."""
GRAPHS = ('float', 'int8-output', 'int8-linear')
PROMPTS = (1, 32, 128, 512, 1000, 1024, 1984)
"""Prompt lengths, the start token included (1 is the start token alone); 1000 is not a whole number of chunk
calls (15 x 64 + 2 x 16 + 8 steps)."""
GENERATIONS = ((32, 16), (1024, 16), (1984, 64), (32, 1024), (1024, 1024))
"""(prompt, generated tokens) generated greedily end to end, on the `int8-output` graph."""
GRID_G = (16, 64, 256, 1024)
"""Generated tokens of the composed grid, besides filling the context."""
CHUNK_CALLS = (64, 16)
"""Prompt tokens per call of the chunk steps: a prompt is read in calls of 64, the rest in calls of 16, the rest one
token at a time."""
TOLERANCE = 1e-4
PERTURBATION = 1e-3
"""Standard deviation of the noise `write_model` adds to every parameter of a random-weight model."""
RECURRENT_GRAPHS = ('step', 'body', *(f'chunk{n}' for n in CHUNK_CALLS))
"""The graphs of an RWKV-7 model, each in the precisions `GRAPHS`: the one-token step; the one-token step without
the output layer (`body`), which reads the prompt tokens whose scores nobody needs, as a Transformer's prompt call
scores only the last; the chunk steps. `body` has no output layer to quantize: its `int8-output` is its float graph."""
LIBRARY_FILES = {
    'float': 'model.onnx',
    'int8-output': 'model_qint8_output.onnx',
    'int8-linear': 'model_qint8_linear.onnx',
}


# --- models ------------------------------------------------------------------------------------------------------


def size_fields(model: str, size: str) -> dict[str, Any]:
    """The `text_config` fields that set a body's size, as the grid sets them (`staticlm_research.scaling`): RWKV-7
    its mixers and the FFN width matched to the Llama body's count; Llama heads of 64 and SwiGLU of round(8d/3)."""
    from staticlm_research.scaling import SIZE

    grid = SIZE[size]
    if MODELS[model][0] == 'rwkv7':
        text = grid.arch2_text_config('rwkv7')
        return {key: text[key] for key in ('mixers', 'hidden_size', 'intermediate_size', 'ffn', 'head_dim')}
    return {
        'hidden_size': grid.d_model,
        'num_hidden_layers': grid.n_layer,
        'num_attention_heads': grid.heads,
        'num_key_value_heads': grid.heads,
        'intermediate_size': grid.intermediate,
    }


def model_config(template: dict[str, Any], model: str, size: str) -> dict[str, Any]:
    """`template` (a trained run's config of this model at any size) with the size fields of `size`.

    Raises:
        ValueError: The template is not of the model's body or input.
    """
    body, input_layer = MODELS[model]
    text = template['text_config']
    found = 'rwkv7' if text.get('model_type') == 'mixer_body' else text.get('model_type')
    if found != body or template['input_embedding'] != input_layer:
        raise ValueError(f'the template of {model} has body {found} and input {template["input_embedding"]}')
    return template | {'text_config': text | size_fields(model, size)}


def architecture(config: dict[str, Any]) -> dict[str, Any]:
    """What fixes a model's computation: the input and output layers, the vocabulary, the table width, and the
    body's config without the fields that do not (dtype, token ids, the training kernel)."""
    ignored = {'pad_token_id', 'bos_token_id', 'eos_token_id', 'dtype', 'torch_dtype', 'rwkv7_kernel', 'use_cache'}
    text = {k: v for k, v in config['text_config'].items() if k not in ignored and not k.startswith('_')}
    top = ('input_embedding', 'output_embedding', 'vocab_size', 'embedding_size')
    return {key: config.get(key) for key in top} | {'text_config': text}


def write_model(directory: Path, config: dict[str, Any], template_dir: Path) -> None:
    """A model of `config` with random weights (seed 0); a static table is the template's.

    Every parameter is moved off its initialisation by noise of `PERTURBATION`: at initialisation norms are all ones,
    biases and some projections all zeros, and the ONNX exporter folds such constants away (a product by ones, a sum
    with zeros), so a freshly initialised model exports a smaller graph than the same model trained (24 fewer nodes
    at 256 x 4 for RWKV-7) and times faster than it would trained."""
    import torch
    from safetensors.torch import load_file

    from staticlm import StaticLMConfig, StaticLMForCausalLM

    table = None
    if config['input_embedding'] != 'learned':
        table = load_file(template_dir / 'model.safetensors')['model.static_table']
    torch.manual_seed(0)
    model = StaticLMForCausalLM(StaticLMConfig(**config), table)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_(torch.randn_like(parameter) * PERTURBATION)
    model.save_pretrained(directory)


def parameter_counts(directory: Path) -> dict[str, int]:
    """Trained parameters (those that require a gradient) and stored values (every tensor of the weights file)."""
    from safetensors import safe_open

    from staticlm import StaticLMForCausalLM

    model = StaticLMForCausalLM.from_pretrained(directory)
    trained = sum(p.numel() for p in model.parameters() if p.requires_grad)
    with safe_open(directory / 'model.safetensors', 'np') as weights:
        stored = sum(int(np.prod(weights.get_slice(key).get_shape())) for key in weights.keys())  # noqa: SIM118 (safe_open is not iterable)
    return {'trained_parameters': trained, 'stored_parameters': stored}


def weight_macs(graph: Path) -> int:
    """Multiply-adds per token of the products with a weight matrix in a float graph read at one position."""
    import onnx

    model = onnx.load(str(graph))
    weights = {t.name: tuple(t.dims) for t in model.graph.initializer}
    return sum(
        int(np.prod(weights[n.input[1]]))
        for n in model.graph.node
        if n.op_type in ('MatMul', 'Gemm') and len(weights.get(n.input[1], ())) == 2
    )


def context_macs(config: dict[str, Any], position: int) -> int:
    """The multiply-adds per token that depend on the state or cache, at `position` earlier tokens: Llama's scores
    and their use (2 d t per layer); RWKV-7's recurrence (`dplr_step`: S a, its outer product with b, v k^T and S q,
    head_dim^2 each per head), the same at every position."""
    text = config['text_config']
    if text.get('model_type') == 'mixer_body':
        return len(text['mixers']) * 4 * text['head_dim'] * text['hidden_size']
    return text['num_hidden_layers'] * 2 * text['hidden_size'] * (position + 1)


# --- the RWKV-7 graphs -------------------------------------------------------------------------------------------


def dplr_chunk_from(state: Any, q: Any, k: Any, v: Any, log_w: Any, a: Any, b: Any) -> tuple[Any, Any]:
    """`mixer_body.dplr_chunked` from the state `state` `(B, heads, d_v, d_k)`, returning the outputs and the last
    state; the length a multiple of `mixer_body.CHUNK`. The unit lower-triangular system is inverted as
    (I + L)(I + L^2)(I + L^4)... (L is strictly lower triangular, so L^CHUNK = 0), which ONNX expresses with products
    alone (it has no triangular solve)."""
    import torch

    from staticlm.models.mixer_body.modeling_mixer_body import CHUNK

    assert CHUNK & (CHUNK - 1) == 0, 'the product form of the inverse needs a power of two'
    n = q.shape[2] // CHUNK
    q, k, v, log_w, a, b = (t.float().unflatten(2, (n, CHUNK)) for t in (q, k, v, log_w, a, b))
    g = log_w.cumsum(-2)
    g_last = g[..., -1:, :]
    a_t, q_t = a * (g - log_w).exp(), q * g.exp()
    b_t, k_t = b * (-g).exp(), k * (-g).exp()
    strict_lower = torch.ones(CHUNK, CHUNK, dtype=torch.bool).tril(-1)
    lower = torch.ones(CHUNK, CHUNK, dtype=torch.bool).tril()
    eye = torch.eye(CHUNK)
    power = (a_t @ b_t.transpose(-1, -2)).masked_fill(~strict_lower, 0)
    inverse = eye + power
    for _ in range(CHUNK.bit_length() - 2):
        power = power @ power
        inverse = inverse @ (eye + power)
    x_v = inverse @ ((a_t @ k_t.transpose(-1, -2)).masked_fill(~strict_lower, 0) @ v)
    x_s = inverse @ a_t
    qb = (q_t @ b_t.transpose(-1, -2)).masked_fill(~lower, 0)
    qk = (q_t @ k_t.transpose(-1, -2)).masked_fill(~lower, 0)
    b_end, k_end = b * (g_last - g).exp(), k * (g_last - g).exp()
    outputs = []
    for i in range(n):
        x = x_v[:, :, i] + x_s[:, :, i] @ state.transpose(-1, -2)
        outputs.append(q_t[:, :, i] @ state.transpose(-1, -2) + qb[:, :, i] @ x + qk[:, :, i] @ v[:, :, i])
        state = (
            state * g_last[:, :, i].exp()
            + x.transpose(-1, -2) @ b_end[:, :, i]
            + v[:, :, i].transpose(-1, -2) @ k_end[:, :, i]
        )
    return torch.stack(outputs, 2).flatten(2, 3), state


def mixer_chunk(model: Any) -> Any:
    """`MixerChunk` of a model whose body is RWKV-7 throughout (built here so that torch loads only when needed)."""
    import torch

    from staticlm.models.mixer_body.modeling_mixer_body import ChannelMix, MixerBody, heads, merge

    class MixerChunk(torch.nn.Module):
        """A chunk step of an RWKV-7 `StaticLMForCausalLM`: `forward(input_ids (B, T), *states)` with `states` as
        `MixerStep` orders them returns the scores of the token after the last `(B, V)` and the states after the
        chunk; T a multiple of `mixer_body.CHUNK`. Its projections read the T positions at once."""

        def __init__(self) -> None:
            super().__init__()
            body = model.model.text_model
            if not isinstance(body, MixerBody) or any(m != 'rwkv7' for m in body.config.mixers or []):
                raise TypeError('the chunk step is written for a body of RWKV-7 layers only')
            if not all(isinstance(layer.ffn, ChannelMix) for layer in body.layers):
                raise TypeError('the chunk step is written for RWKV-7 channel mixes only')
            self.model, self.body = model, body
            self.layers: list[Any] = list(body.layers)

        def forward(self, input_ids: torch.Tensor, *states: torch.Tensor) -> tuple[torch.Tensor, ...]:
            stem = self.model.model
            x = stem.input_embedding(input_ids, stem.input_table)
            shared: dict[str, Any] = {}
            new: list[torch.Tensor] = []
            for i, layer in enumerate(self.layers):
                previous, state, previous_ffn = states[3 * i : 3 * i + 3]
                mixer = layer.mixer
                h = layer.mixer_norm(x)
                r, k, v, log_w, a, b, g = mixer._inputs(h, torch.cat([previous[:, None], h[:, :-1]], 1), shared)
                out, state = dplr_chunk_from(state, *(heads(t, mixer.head_dim) for t in (r, k, v, log_w, a, b)))
                x = x + mixer._output(merge(out), r, k, v, g)
                h2 = layer.ffn_norm(x)
                x = x + layer.ffn._mix(h2, torch.cat([previous_ffn[:, None], h2[:, :-1]], 1))
                new += [h[:, -1], state, h2[:, -1]]
            logits = self.model.lm_head(self.body.norm(x[:, -1:]), self.model.output_table)[:, 0]
            return (logits, *new)

    return MixerChunk().eval()


def mixer_body_step(step: Any) -> Any:
    """The one-token step of a `MixerStep` without the output layer: `forward(input_ids (B, 1), *states)` returns the
    next states and the last layer's output `hidden` (B, H), before the final norm. `hidden` is returned so that the
    exporter keeps the last layer's channel mix, whose output no state reads: a Transformer's prompt call also runs
    every layer at every prompt position and drops only the output layer's work outside the last position."""
    import torch

    if step.has_cache:
        raise TypeError('the body step is written for bodies without cache buffers')

    class BodyStep(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.step = step

        def forward(self, input_ids: torch.Tensor, *states: torch.Tensor) -> tuple[torch.Tensor, ...]:
            stem = self.step.model.model
            x = stem.input_embedding(input_ids, stem.input_table)[:, 0]
            shared: dict[str, Any] = {}
            new: list[torch.Tensor] = []
            start = 0
            for layer, count in zip(self.step.layers, self.step.counts, strict=True):
                x, state = layer.step(x, tuple(states[start : start + count]), shared)
                new += state
                start += count
            return (*new, x)

    return BodyStep().eval()


def export_body(body: Any, step: Any, path: Path) -> None:
    import torch

    from staticlm.backend.onnx import ONNX_OPSET

    states = step.initial_states(2)
    batch = torch.export.Dim('batch')
    with torch.no_grad():
        program = torch.onnx.export(
            body,
            (torch.zeros(2, 1, dtype=torch.long), *states),
            dynamo=True,
            opset_version=ONNX_OPSET,
            input_names=['input_ids', *(f'state.{i}' for i in range(len(states)))],
            output_names=[*(f'new.{i}' for i in range(len(states))), 'hidden'],
            dynamic_shapes=({0: batch}, tuple({0: batch} for _ in states)),
            external_data=False,
            verbose=False,
        )
    assert program is not None
    program.save(str(path))


def export_chunk(chunk: Any, step: Any, path: Path, length: int) -> None:
    """Export `chunk` for calls of `length` tokens at any batch."""
    import torch

    from staticlm.backend.onnx import ONNX_OPSET

    states = step.initial_states(2)
    batch = torch.export.Dim('batch')
    with torch.no_grad():
        program = torch.onnx.export(
            chunk,
            (torch.zeros(2, length, dtype=torch.long), *states),
            dynamo=True,
            opset_version=ONNX_OPSET,
            input_names=['input_ids', *(f'state.{i}' for i in range(len(states)))],
            output_names=['logits', *(f'new.{i}' for i in range(len(states)))],
            dynamic_shapes=({0: batch}, tuple({0: batch} for _ in states)),
            external_data=False,
            verbose=False,
        )
    assert program is not None
    program.save(str(path))


def quantize_linear(float_path: Path, path: Path) -> int:
    """Every product with a weight matrix in int8, as `staticlm.export_dynamic_quantized_onnx_model(layers='linear')`
    quantizes a staticlm graph (dynamic, per tensor, QInt8); returns how many.

    Raises:
        ValueError: The quantizer made another number of matrices int8.
    """
    import onnx
    from onnxruntime.quantization import QuantType, quantize_dynamic

    graph = onnx.load(str(float_path)).graph
    weights = {t.name: tuple(t.dims) for t in graph.initializer}
    # quantize_dynamic turns each Gemm into a MatMul of a new name first, so the layers are chosen by type and the
    # check counts what it made, as staticlm's own quantization does.
    selected = [
        n.name for n in graph.node if n.op_type in ('MatMul', 'Gemm') and len(weights.get(n.input[1], ())) == 2
    ]
    quantize_dynamic(
        float_path, path, op_types_to_quantize=['MatMul', 'Gemm'], nodes_to_quantize=None, per_channel=False,
        weight_type=QuantType.QInt8,
    )  # fmt: skip
    made = sum(n.op_type == 'MatMulInteger' for n in onnx.load(str(path)).graph.node)
    if made != len(selected):
        raise ValueError(f'the quantizer made {made} of the {len(selected)} weight matrices int8')
    return made


# --- runners -----------------------------------------------------------------------------------------------------


class Runner(Protocol):
    def reset(self) -> None: ...

    def prompt(self, ids: np.ndarray) -> np.ndarray: ...

    def step(self, ids: np.ndarray) -> np.ndarray: ...


class LibraryRunner:
    """staticlm's `OnnxBackend`: a prompt in one call, then one token per call, its cache bookkeeping included."""

    def __init__(self, backend: Any) -> None:
        self.backend, self.length = backend, 0

    def reset(self) -> None:
        self.backend.reset()
        self.length = 0

    def prompt(self, ids: np.ndarray) -> np.ndarray:
        positions = np.arange(self.length, self.length + ids.shape[1], dtype=np.int64)[None]
        self.length += ids.shape[1]
        return np.asarray(self.backend.logits(ids, positions))

    step = prompt


class RecurrentRunner:
    """An RWKV-7 step graph; optionally its body step (`mixer_body_step`), which then reads every prompt token but
    the last one at a time, and chunk graphs `{tokens per call: session}` that read a prompt first, the longest calls
    first; the states kept as numpy arrays."""

    def __init__(self, step: Any, chunks: dict[int, Any] | None = None, body: Any = None) -> None:
        self.step_session, self.body_session = step, body
        self.chunks = dict(sorted((chunks or {}).items(), reverse=True))
        self.names = [i.name for i in step.get_inputs()[1:]]
        self.shapes = [[1, *i.shape[1:]] for i in step.get_inputs()[1:]]
        self.reset()

    def reset(self) -> None:
        self.states = [np.zeros(shape, dtype=np.float32) for shape in self.shapes]

    def _run(self, session: Any, ids: np.ndarray) -> np.ndarray:
        out = session.run(None, {'input_ids': ids} | dict(zip(self.names, self.states, strict=True)))
        self.states = out[1:]
        return np.asarray(out[0])

    def step(self, ids: np.ndarray) -> np.ndarray:
        return self._run(self.step_session, ids)

    def prompt(self, ids: np.ndarray) -> np.ndarray:
        logits, start = np.empty(0, dtype=np.float32), 0
        for length, session in self.chunks.items():
            while ids.shape[1] - start >= length:
                logits = self._run(session, ids[:, start : start + length])
                start += length
        for t in range(start, ids.shape[1]):
            if self.body_session is not None and t < ids.shape[1] - 1:
                feed = {'input_ids': ids[:, t : t + 1]} | dict(zip(self.names, self.states, strict=True))
                self.states = self.body_session.run(None, feed)[: len(self.names)]
            else:
                logits = self.step(ids[:, t : t + 1])
        return logits


def checked(scores: np.ndarray) -> np.ndarray:
    if not np.isfinite(scores).all():
        raise ValueError('the graph gave a score that is not finite')
    return scores


def decode_pass(runner: Runner, ids: np.ndarray) -> tuple[list[float], list[float]]:
    """`ids` `(1, T)` fed one at a time from the empty state: per step the seconds of the call, and of the call and
    the argmax over its scores (the token is chosen and discarded: the next id is the given one)."""
    runner.reset()
    steps, tokens = [], []
    scores = np.empty(0, dtype=np.float32)
    for t in range(ids.shape[1]):
        start = time.perf_counter()
        scores = runner.step(ids[:, t : t + 1])
        called = time.perf_counter()
        scores.argmax(-1)
        end = time.perf_counter()
        steps.append(called - start)
        tokens.append(end - start)
    checked(scores)
    return steps, tokens


def generate(runner: Runner, prompt: np.ndarray, new_tokens: int) -> tuple[float, float, list[int]]:
    """Greedy generation of `new_tokens` after `prompt` `(1, P)` from the empty state, stopped only by the count:
    seconds to the first token, seconds in all, and the tokens."""
    runner.reset()
    start = time.perf_counter()
    token = runner.prompt(prompt).argmax(-1)
    first = time.perf_counter()
    tokens = [int(token[0])]
    for _ in range(new_tokens - 1):
        token = runner.step(token[:, None].astype(np.int64)).argmax(-1)
        tokens.append(int(token[0]))
    return first - start, time.perf_counter() - start, tokens


def entry_round(runner: Runner, mode: str, graph: str, random_ids: np.ndarray, text: np.ndarray) -> dict[str, Any]:
    """One timed round of an entry (see the module's docstring)."""
    result: dict[str, Any] = {}
    # Untimed calls first, so that no timed call of any entry pays for a session's first run in a round: a prompt
    # of 64 + 16 + 1 + 1 tokens runs every graph of every mode once, then one step.
    runner.reset()
    runner.prompt(random_ids[:, :82])
    runner.step(random_ids[:, 82:83])
    if mode != 'chunk':
        result['step_s'], result['token_s'] = decode_pass(runner, random_ids)
    result['prompt_s'] = {str(p): generate(runner, text[:, :p], 1)[0] for p in PROMPTS}
    if graph == 'int8-output':
        result['generate_s'] = {}
        for p, g in GENERATIONS:
            ttft, total, _ = generate(runner, text[:, :p], g)
            result['generate_s'][f'{p}_{g}'] = [ttft, total]
    return result


# --- data and conditions -----------------------------------------------------------------------------------------


def text_block(data: str, tokenizer_dir: Path) -> np.ndarray:
    """The first dev block of `CONTEXT` tokens, cut as `staticlm eval` cuts them (special tokens around every text)."""
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir)
    ids: list[int] = []
    for text in pq.read_table(data, columns=['text']).column('text').to_pylist():
        if text.strip():
            ids += tokenizer(text, add_special_tokens=True)['input_ids']
        if len(ids) >= CONTEXT:
            return np.asarray([ids[:CONTEXT]], dtype=np.int64)
    raise ValueError(f'the data holds fewer than {CONTEXT} tokens')


def machine() -> dict[str, Any]:
    cpu = platform.processor()
    info = Path('/proc/cpuinfo')
    if info.is_file():
        cpu = next(
            line.split(':', 1)[1].strip() for line in info.read_text().splitlines() if line.startswith('model name')
        )
    affinity = (
        sorted(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else list(range(os.cpu_count() or 1))
    )
    return {'cpu': cpu, 'affinity': affinity, 'load_1min': os.getloadavg()[0]}


def versions() -> dict[str, str]:
    import onnx
    import onnxruntime

    import staticlm

    return {
        'python': platform.python_version(),
        'onnxruntime': onnxruntime.__version__,
        'onnx': onnx.__version__,
        'numpy': np.__version__,
        'staticlm': staticlm.__version__,
        'commit': os.environ.get('CPU_SPEED_COMMIT', ''),
    }


# --- build ---------------------------------------------------------------------------------------------------------


def graph_path(directory: Path, graph: str, kind: str = 'step') -> Path:
    """A graph's file: staticlm's own files for Llama, `<kind>_<graph>.onnx` for RWKV-7 (`body` has no output layer,
    so its `int8-output` is its float graph)."""
    if (directory / 'onnx').is_dir():
        return directory / 'onnx' / LIBRARY_FILES[graph]
    if kind == 'body' and graph == 'int8-output':
        graph = 'float'
    return directory / f'{kind}_{graph}.onnx'


def build_rwkv7(directory: Path, blocks: np.ndarray) -> dict[str, Any]:
    """Export the RWKV-7 graphs of the model in `directory` that are missing, and check them: the float step against
    PyTorch, and in every precision the prompt read by chunks or by the body step against the prompt read by the step
    graph alone."""
    import onnxruntime as ort
    import torch
    from mixer_step_onnx import check, export_step
    from recurrent_step_onnx import quantize_output
    from transformers import AutoModelForCausalLM

    from staticlm.models.mixer_body import MixerStep

    model = AutoModelForCausalLM.from_pretrained(directory, dtype=torch.float32).eval()
    step = MixerStep(model).eval()
    exports: dict[str, Any] = {
        'step': lambda path: export_step(step, path),
        'body': lambda path: export_body(mixer_body_step(step), step, path),
        **{f'chunk{n}': (lambda path, n=n: export_chunk(mixer_chunk(model), step, path, n)) for n in CHUNK_CALLS},
    }
    checks: dict[str, Any] = {}
    for kind, export in exports.items():
        float_path = graph_path(directory, 'float', kind)
        stale = kind == 'body' and float_path.exists() and 'hidden' not in output_names(float_path)
        if stale or not float_path.exists():
            export(float_path)
        output_path, linear_path = (
            graph_path(directory, 'int8-output', kind),
            graph_path(directory, 'int8-linear', kind),
        )
        if kind != 'body' and (stale or not output_path.exists()):
            quantize_output(float_path, output_path, model.config.vocab_size)
        if stale or not linear_path.exists():
            checks[f'{kind}_int8_linear_matrices'] = quantize_linear(float_path, linear_path)
    onnx_ce, torch_ce = check(model, step, graph_path(directory, 'float', 'step'), blocks)
    checks |= {'step_dev_ce_onnx': onnx_ce, 'step_dev_ce_torch': torch_ce, 'step_blocks': len(blocks)}
    if not abs(onnx_ce - torch_ce) <= TOLERANCE:
        raise ValueError(f'the step graph scores {onnx_ce}, PyTorch {torch_ce}')
    # Two calls of 64, one of 16 and 5 tokens, then one more step.
    prompt, following = blocks[:1, :149], blocks[:1, 149:150]
    for graph in GRAPHS:
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        sessions = {
            kind: ort.InferenceSession(str(graph_path(directory, graph, kind)), options) for kind in RECURRENT_GRAPHS
        }
        chunks = {n: sessions[f'chunk{n}'] for n in CHUNK_CALLS}
        stepwise = RecurrentRunner(sessions['step'])
        expected = stepwise.prompt(prompt), stepwise.step(following)
        for mode, runner in (
            ('chunk', RecurrentRunner(sessions['step'], chunks, sessions['body'])),
            ('body', RecurrentRunner(sessions['step'], body=sessions['body'])),
        ):
            got = runner.prompt(prompt), runner.step(following)
            difference = float(max(np.abs(a - b).max() for a, b in zip(expected, got, strict=True)))
            checks[f'{mode}_vs_step_{graph}_max_abs'] = difference
            if graph == 'float' and not difference <= 1e-3:
                raise ValueError(f'the prompt read by {mode} differs from the step graph by {difference}')
    return checks


def build_llama(directory: Path) -> dict[str, Any]:
    from staticlm import export_dynamic_quantized_onnx_model, export_onnx_model

    export_onnx_model(str(directory))  # checks its graph against the model
    for layers in ('output', 'linear'):
        export_dynamic_quantized_onnx_model(str(directory), layers=layers)
    return {'export_check': 'staticlm export_onnx_model'}


def output_names(path: Path) -> list[str]:
    import onnx

    return [o.name for o in onnx.load(str(path), load_external_data=False).graph.output]


def op_counts(path: Path) -> dict[str, int]:
    """Nodes of a graph by operator type."""
    import onnx

    counts: dict[str, int] = {}
    for node in onnx.load(str(path)).graph.node:
        counts[node.op_type] = counts.get(node.op_type, 0) + 1
    return dict(sorted(counts.items()))


def file_sizes(directory: Path, model: str) -> dict[str, float]:
    return {
        f'{kind}_{graph}': graph_path(directory, graph, kind).stat().st_size / 1e6
        for graph in GRAPHS
        for kind in (RECURRENT_GRAPHS if MODELS[model][0] == 'rwkv7' else ('step',))
    }


def build(args: argparse.Namespace) -> None:
    import pyarrow.parquet as pq
    from recurrent_step_onnx import dev_blocks
    from transformers import AutoTokenizer

    import staticlm_research  # noqa: F401 (registers the research bodies)

    templates = dict(pair.split('=', 1) for pair in args.template)
    trained = dict(pair.split('=', 1) for pair in args.trained)
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    texts = pq.read_table(args.data, columns=['text']).column('text').to_pylist()
    blocks = dev_blocks(tokenizer, texts, args.check_blocks)
    names = [(model, model) for model in MODELS] + [(f'{model}-random', model) for model in args.random_twin]
    for name, model in names:
        directory = args.root / 'models' / f'{name}_{args.size}'
        if (directory / 'info.json').exists():
            # A model built before the body step: export what is missing and check again.
            built = json.loads((directory / 'info.json').read_text())
            body_path = graph_path(directory, 'float', 'body')
            if MODELS[model][0] == 'rwkv7' and (not body_path.exists() or 'hidden' not in output_names(body_path)):
                built['checks'] |= build_rwkv7(directory, blocks)
                built['file_mb'] = file_sizes(directory, model)
            built['checks']['float_graph_ops'] = op_counts(graph_path(directory, 'float'))
            (directory / 'info.json').write_text(json.dumps(built, indent=1) + '\n')
            continue
        directory.mkdir(parents=True, exist_ok=True)
        template_dir = Path(templates[model])
        config = model_config(json.loads((template_dir / 'config.json').read_text()), model, args.size)
        source = trained.get(model) if name == model else None
        info: dict[str, Any] = {'model': model, 'name': name, 'size': args.size, 'weights': 'random'}
        if source is not None:
            run_config = json.loads((Path(source) / 'config.json').read_text())
            if architecture(run_config) != architecture(config):
                raise ValueError(f'{source} is not the architecture of {model} at {args.size}')
            for file in ('config.json', 'model.safetensors'):
                shutil.copy(Path(source) / file, directory / file)
            info |= {'weights': 'trained', 'run': Path(source).name}
        else:
            write_model(directory, config, template_dir)
        tokenizer.save_pretrained(directory)
        info['architecture'] = architecture(json.loads((directory / 'config.json').read_text()))
        info |= parameter_counts(directory)
        checks = build_rwkv7(directory, blocks) if MODELS[model][0] == 'rwkv7' else build_llama(directory)
        macs = weight_macs(graph_path(directory, 'float'))
        saved = json.loads((directory / 'config.json').read_text())
        checks['float_graph_ops'] = op_counts(graph_path(directory, 'float'))
        info |= {
            'checks': checks,
            'weight_macs_per_token': macs,
            'macs_per_token': {str(t): macs + context_macs(saved, t) for t in (0, 1023, CONTEXT - 1)},
            'file_mb': file_sizes(directory, model),
        }
        (directory / 'info.json').write_text(json.dumps(info, indent=1) + '\n')
        print(json.dumps({k: info[k] for k in ('name', 'weights', 'trained_parameters', 'stored_parameters')}))
    # A random-weight model must export the graph its trained twin exports, or it times a different computation.
    built = [json.loads(p.read_text()) for p in sorted((args.root / 'models').glob(f'*_{args.size}/info.json'))]
    for model in MODELS:
        shapes = {json.dumps(i['checks']['float_graph_ops']) for i in built if i['model'] == model}
        if len(shapes) > 1:
            raise ValueError(f'{model} at {args.size}: trained and random models export different graphs: {shapes}')


# --- time ----------------------------------------------------------------------------------------------------------


def open_entries(
    root: Path, size: str, threads: int, names: Sequence[str] = (), graphs: Sequence[str] = GRAPHS
) -> dict[str, tuple[Runner, str, str]]:
    """Per entry `<name>|<graph>|<mode>`: its runner, mode and graph."""
    import onnxruntime as ort

    from staticlm.backend.onnx import OnnxBackend
    from staticlm_research.step_time import session_options

    def session(path: Path) -> Any:
        return ort.InferenceSession(str(path), session_options(threads), providers=['CPUExecutionProvider'])

    entries: dict[str, tuple[Runner, str, str]] = {}
    for directory in sorted((root / 'models').glob(f'*_{size}')):
        info = json.loads((directory / 'info.json').read_text())
        if names and info['name'] not in names:
            continue
        for graph in graphs:
            if MODELS[info['model']][0] == 'llama':
                runners: dict[str, Runner] = {
                    'call': LibraryRunner(OnnxBackend(session(graph_path(directory, graph))))
                }
            else:
                step = session(graph_path(directory, graph, 'step'))
                body = session(graph_path(directory, graph, 'body'))
                runners = {
                    'step': RecurrentRunner(step, body=body),
                    'chunk': RecurrentRunner(
                        step, {n: session(graph_path(directory, graph, f'chunk{n}')) for n in CHUNK_CALLS}, body
                    ),
                }
            for mode, runner in runners.items():
                entries[f'{info["name"]}|{graph}|{mode}'] = (runner, mode, graph)
    return entries


def time_command(args: argparse.Namespace) -> None:
    if (args.names or len(args.graphs) < len(GRAPHS)) and not args.tag:
        raise SystemExit('a subset of models or graphs goes to its own --tag, not over the full raw file')
    start = machine()
    if len(start['affinity']) != args.threads:
        raise SystemExit(f'the process may run on {len(start["affinity"])} CPUs, not {args.threads}: pin it')
    if start['load_1min'] > args.load_limit:
        raise SystemExit(f'load average {start["load_1min"]} above {args.load_limit}: the node is not quiet')
    tokenizer_dir = next((args.root / 'models').glob(f'*_{args.size}'))
    text = text_block(args.data, tokenizer_dir)
    vocab = json.loads((tokenizer_dir / 'config.json').read_text())['vocab_size']
    random_ids = np.random.default_rng(0).integers(0, vocab, (1, CONTEXT), dtype=np.int64)
    entries = open_entries(args.root, args.size, args.threads, args.names, args.graphs)

    from staticlm_research.step_time import alternate

    started = time.time()
    rounds = alternate(
        entries, lambda e: entry_round(e[0], e[1], e[2], random_ids, text), args.reps
    )  # fmt: skip
    end = machine()
    conditions = {
        'size': args.size,
        'threads': args.threads,
        'reps': args.reps,
        'warmup_rounds': 1,
        'order': 'entries in turn, the order reversed every round',
        'batch': 1,
        'context': CONTEXT,
        'chunk_calls': list(CHUNK_CALLS),
        'seconds': time.time() - started,
        'start': start,
        'end': end,
        'versions': versions(),
    }
    out = args.root / ('raw' if not args.tag else f'raw-{args.tag}') / f'{args.size}_t{args.threads}.jsonl'
    out.parent.mkdir(parents=True, exist_ok=True)
    partial = out.with_name(out.name + '.partial')
    with open(partial, 'w') as f:
        f.write(json.dumps({'conditions': conditions}) + '\n')
        for key, results in rounds.items():
            f.writelines(json.dumps({'entry': key, 'rep': rep, **rounded(r)}) + '\n' for rep, r in enumerate(results))
    os.replace(partial, out)
    print(
        json.dumps({k: v for k, v in conditions.items() if k not in ('start', 'end')} | {'end_load': end['load_1min']})
    )


def rounded(value: Any) -> Any:
    if isinstance(value, float):
        return round(value, 8)
    if isinstance(value, list):
        return [rounded(v) for v in value]
    if isinstance(value, dict):
        return {k: rounded(v) for k, v in value.items()}
    return value


# --- memory --------------------------------------------------------------------------------------------------------


def memory_command(args: argparse.Namespace) -> None:
    from staticlm_research import ort_probe

    tokenizer_dir = next((args.root / 'models').glob(f'*_{args.size}'))
    ids = args.root / 'raw' / f'memory_ids_{args.size}.npy'
    ids.parent.mkdir(parents=True, exist_ok=True)
    np.save(ids, text_block(args.data, tokenizer_dir))
    rows = []
    for directory in sorted((args.root / 'models').glob(f'*_{args.size}')):
        name = json.loads((directory / 'info.json').read_text())['name']
        for graph in GRAPHS:
            command = [sys.executable, '-P', ort_probe.__file__, str(graph_path(directory, graph)), str(ids)]
            probe = json.loads(
                subprocess.run(command, check=True, capture_output=True, text=True).stdout.splitlines()[-1]
            )
            rows.append({'name': name, 'size': args.size, 'graph': graph, 'positions': CONTEXT} | probe)
    (args.root / 'raw' / f'memory_{args.size}.json').write_text(json.dumps(rows, indent=1) + '\n')


# --- the frozen table's storage ---------------------------------------------------------------------------------

TABLE_KINDS = ('fp16', 'int8')
"""How the frozen table may be stored, as `staticlm_research.analyses.stored_table` defines them: half precision, or
int8 with one float32 scale per row (symmetric)."""


def store_table(source: Path, target: Path, kind: str, rows: int) -> None:
    """`source` with the one table of `rows` rows that a Gather or GatherND reads stored as `kind`: the same gather
    reads the stored rows and a Cast (and for int8 the row's scale, gathered alike) turns the rows it reads back into
    float32.

    Raises:
        ValueError: The graph has not exactly one such table.
    """
    import onnx
    from onnx import helper, numpy_helper

    model = onnx.load(str(source))
    graph = model.graph
    weights = {t.name: t for t in graph.initializer}
    found = [
        (i, n)
        for i, n in enumerate(graph.node)
        if n.op_type in ('Gather', 'GatherND') and n.input[0] in weights and len(weights[n.input[0]].dims) == 2
        and weights[n.input[0]].dims[0] == rows
    ]  # fmt: skip
    if len(found) != 1:
        raise ValueError(f'{source} has {len(found)} tables of {rows} rows read by a Gather, not one')
    index, gather = found[0]
    table = numpy_helper.to_array(weights[gather.input[0]]).astype(np.float32)
    name, out = gather.input[0], gather.output[0]
    graph.initializer.remove(weights[name])
    float32 = onnx.TensorProto.FLOAT

    def read(stored: str, output: str) -> Any:
        node = onnx.NodeProto()
        node.CopyFrom(gather)
        node.name = f'{gather.name}_{stored}'
        node.input[0], node.output[0] = stored, output
        return node

    if kind == 'fp16':
        graph.initializer.append(numpy_helper.from_array(table.astype(np.float16), f'{name}_fp16'))
        nodes = [
            read(f'{name}_fp16', f'{out}_fp16'),
            helper.make_node('Cast', [f'{out}_fp16'], [out], to=float32),
        ]
    elif kind == 'int8':
        scale = np.maximum(np.abs(table).max(1, keepdims=True) / 127, np.finfo(np.float32).tiny).astype(np.float32)
        graph.initializer.append(numpy_helper.from_array(np.round(table / scale).astype(np.int8), f'{name}_int8'))
        graph.initializer.append(numpy_helper.from_array(scale, f'{name}_scale'))
        nodes = [
            read(f'{name}_int8', f'{out}_int8'),
            helper.make_node('Cast', [f'{out}_int8'], [f'{out}_values'], to=float32),
            read(f'{name}_scale', f'{out}_scale'),
            helper.make_node('Mul', [f'{out}_values', f'{out}_scale'], [out]),
        ]
    else:
        raise ValueError(f'kind must be one of {TABLE_KINDS}, not {kind!r}')
    graph.node.remove(gather)
    for offset, node in enumerate(nodes):
        graph.node.insert(index + offset, node)
    onnx.checker.check_model(model)
    onnx.save(model, str(target))


def step_losses(path: Path, blocks: np.ndarray) -> np.ndarray:
    """Cross-entropy per block of a step graph fed each block one token at a time from the empty state."""
    import onnxruntime as ort

    runner = RecurrentRunner(ort.InferenceSession(str(path), providers=['CPUExecutionProvider']))
    losses = []
    for block in blocks:
        runner.reset()
        total = 0.0
        for t in range(len(block) - 1):
            scores = runner.step(block[None, t : t + 1])[0].astype(np.float64)
            top = scores.max()
            total += top + np.log(np.exp(scores - top).sum()) - scores[block[t + 1]]
        losses.append(total / (len(block) - 1))
    return np.asarray(losses)


def tables_command(args: argparse.Namespace) -> None:
    """Per StaticLM model of the size: the step graph of `int8-output` with the frozen table as stored in float32 and
    as each of `TABLE_KINDS`: file size, peak memory (`ort_probe`, as `memory`), and, with trained weights, the dev
    cross-entropy of each over `--blocks` blocks of 512 and its change from float32 (mean and standard error over the
    blocks)."""
    import pyarrow.parquet as pq
    from recurrent_step_onnx import dev_blocks
    from transformers import AutoTokenizer

    from staticlm_research import ort_probe

    rows = []
    ids_path = args.root / 'raw' / f'tables_ids_{args.size}.npy'
    for directory in sorted((args.root / 'models').glob(f'*_{args.size}')):
        info = json.loads((directory / 'info.json').read_text())
        if info['architecture']['input_embedding'] != 'static':
            continue
        base = graph_path(directory, 'int8-output')
        graphs = {'fp32': base}
        for kind in TABLE_KINDS:
            graphs[kind] = directory / f'step_int8-output_table-{kind}.onnx'
            store_table(base, graphs[kind], kind, info['architecture']['vocab_size'])
        tokenizer = AutoTokenizer.from_pretrained(directory)
        if not ids_path.exists():
            ids_path.parent.mkdir(parents=True, exist_ok=True)
            np.save(ids_path, text_block(args.data, directory))
        blocks = None
        if info['weights'] == 'trained':
            texts = pq.read_table(args.data, columns=['text']).column('text').to_pylist()
            blocks = dev_blocks(tokenizer, texts, args.blocks)
        losses = {kind: step_losses(path, blocks) for kind, path in graphs.items()} if blocks is not None else {}
        for kind, path in graphs.items():
            command = [sys.executable, '-P', ort_probe.__file__, str(path), str(ids_path)]
            out = subprocess.run(command, check=True, capture_output=True, text=True).stdout
            row = {'name': info['name'], 'size': args.size, 'graph': 'int8-output', 'table': kind,
                   'file_mb': path.stat().st_size / 1e6} | json.loads(out.splitlines()[-1])  # fmt: skip
            if losses:
                change = losses[kind] - losses['fp32']
                row |= {'dev_ce': float(losses[kind].mean()), 'ce_change': float(change.mean()),
                        'ce_change_se': float(change.std(ddof=1) / len(change) ** 0.5), 'blocks': len(change)}  # fmt: skip
            rows.append(row)
            print(json.dumps(row))
    (args.root / 'raw' / f'tables_{args.size}.json').write_text(json.dumps(rows, indent=1) + '\n')


# --- training compute ------------------------------------------------------------------------------------------

TRAIN_FLOPS_PER_FORWARD_MAC = 6
"""Training FLOPs per forward multiply-add: 2 FLOPs per multiply-add, and the backward pass counted as twice the
forward (forward + backward = 3 x forward). This is the convention behind Kaplan et al. (2020)'s C = 6N and the one
Hoffmann et al. (2022, appendix F) apply to their full count, and the one paper 1's design (section 2.2) writes as
6 x (every matrix product). Candidates it hides: 3 x forward MACs for the training cost in multiply-adds (no factor
2); 4 x forward with activation recomputation; Kaplan's 6N leaves the embeddings out of N, which this file does
not (it counts every product, as Porian et al. 2024 recommend). Change it here and nowhere else."""
TABLE_WIDTH = 256
VOCAB = 29528


def training_macs(model: str, size: str) -> dict[str, Any]:
    """Forward multiply-adds per token when a sequence of `CONTEXT` tokens is processed as in training, split into
    input, body (weights, and the products that read other positions) and output layer, with the formula of each.
    Elementwise operations, norms, softmax and the gather of a table row are not counted."""
    from staticlm_research.scaling import SIZE

    grid = SIZE[size]
    d, layers, (body, input_layer) = grid.d_model, grid.n_layer, MODELS[model]
    row: dict[str, Any] = {'model': model, 'size': size, 'd_model': d, 'n_layer': layers, 'vocab': VOCAB,
                           'context': CONTEXT}  # fmt: skip
    if input_layer == 'static':
        row |= {'input_macs': TABLE_WIDTH * d, 'input_formula': 'w d (the linear map from the 256-wide frozen row)'}
    else:
        row |= {'input_macs': 0, 'input_formula': '0 (a row of the learned table is read, not multiplied)'}
    if body == 'rwkv7':
        text = grid.arch2_text_config('rwkv7')
        ffn, rank, head = text['intermediate_size'], text['lora_rank'], text['head_dim']
        row |= {
            'ffn': ffn,
            'body_weight_macs': layers * (4 * d * d + 8 * rank * d + 2 * d * ffn) + (layers - 1) * 2 * rank * d,
            'body_weight_formula': 'L (4 d^2 + 8 r d + 2 d f) + (L - 1) 2 r d: r, k, v, output; the low-rank maps of '
            'decay and in-context rate (r each way) and gate (2r); channel mix; the value residual after layer 1',
            'body_context_macs': layers * 4 * head * d,
            'body_context_formula': 'L 4 h d: the recurrence in its step form (S a, (S a) b^T, v k^T, S q; h^2 per '
            'head), the same at every position; the chunked kernels that train it do more products, not counted',
        }  # fmt: skip
    else:
        ffn = grid.intermediate
        row |= {
            'ffn': ffn,
            'body_weight_macs': layers * (4 * d * d + 3 * d * ffn),
            'body_weight_formula': 'L (4 d^2 + 3 d f): q, k, v, output; SwiGLU gate, up, down',
            'body_context_macs': layers * d * (CONTEXT + 1),
            'body_context_formula': 'L 2 d (T + 1) / 2: q k^T and the weighted sum of v over the (T + 1) / 2 '
            'positions a causal position attends on average; Kaplan et al.\'s 2 L n_ctx d FLOPs is L d T MACs',
        }  # fmt: skip
    row |= {'output_macs': d * VOCAB, 'output_formula': 'd V (every position is scored in training)'}
    forward = row['input_macs'] + row['body_weight_macs'] + row['body_context_macs'] + row['output_macs']
    row |= {
        'forward_macs': forward,
        'train_flops_per_forward_mac': TRAIN_FLOPS_PER_FORWARD_MAC,
        'train_flops_per_token': TRAIN_FLOPS_PER_FORWARD_MAC * forward,
    }
    return row


def compute_command(args: argparse.Namespace) -> None:
    """Write `ROOT/compute/training_macs.csv`, and check each row's weight products against the decode graph of the
    built model where one exists (`weight_macs` of its float graph: input + body weights + output)."""
    rows = []
    for size in SIZES:
        for model in MODELS:
            row = training_macs(model, size)
            info_path = args.root / 'models' / f'{model}_{size}' / 'info.json'
            if info_path.exists():
                graph = json.loads(info_path.read_text())['weight_macs_per_token']
                counted = row['input_macs'] + row['body_weight_macs'] + row['output_macs']
                if graph != counted:
                    raise ValueError(f'{model} {size}: the graph holds {graph} weight MACs, the formula {counted}')
                row['checked_against_graph'] = graph
            rows.append(row)
    write_csv(args.root / 'compute' / 'training_macs.csv', rows)


# --- report --------------------------------------------------------------------------------------------------------

BINS = 32
"""Positions per bin of the per-position curves."""
RANGES = {'ctx0-63': (0, 64), 'ctx1024-1087': (1024, 1088), 'ctx1984-2047': (1984, 2048), 'all': (0, CONTEXT)}


def summary(values: Sequence[float]) -> tuple[float, float, float]:
    return statistics.median(values), min(values), max(values)


def composed(prompt_s: float, token_s: Sequence[float], p: int, g: int) -> float:
    """Seconds to generate `g` tokens after a prompt of `p`: the prompt with its first token, then `g - 1` steps at
    positions p to p + g - 2 (a step at index t reads t earlier tokens)."""
    return prompt_s + float(sum(token_s[p : p + g - 1]))


def grid_cells() -> list[tuple[int, int]]:
    """(prompt, generated) of the composed grid: `GRID_G` within the context, and the rest of the context."""
    return [(p, g) for p in PROMPTS for g in sorted({*(g for g in GRID_G if p + g <= CONTEXT), CONTEXT - p})]


def wins_from(fast: np.ndarray, slow: np.ndarray) -> int | None:
    """Given times by generated count (index g - 1), the smallest count from which `fast` is below `slow` at every
    larger count; `None` when it is not at the largest."""
    below = fast < slow
    if not below[-1]:
        return None
    losing = np.flatnonzero(~below)
    return int(losing[-1]) + 2 if len(losing) else 1


def wins_until(fast: np.ndarray, slow: np.ndarray) -> int | None:
    """The largest count up to which `fast` is below `slow` at every smaller count; `None` when it is not at 1."""
    losing = np.flatnonzero(~(fast < slow))
    if len(losing) and losing[0] == 0:
        return None
    return int(losing[0]) if len(losing) else len(fast)


def composed_curve(prompt_s: float, token_s: Sequence[float], p: int) -> np.ndarray:
    """`composed` for every generated count 1 to CONTEXT - p."""
    steps = np.asarray(token_s[p : CONTEXT - 1], dtype=np.float64)
    return prompt_s + np.concatenate([[0.0], np.cumsum(steps)])[: CONTEXT - p]


def load_raw(
    root: Path,
) -> tuple[dict[tuple[str, int], dict[str, Any]], dict[tuple[str, int, str], list[dict[str, Any]]]]:
    conditions: dict[tuple[str, int], dict[str, Any]] = {}
    entries: dict[tuple[str, int, str], list[dict[str, Any]]] = {}
    for path in sorted((root / 'raw').glob('*_t*.jsonl')):
        lines = [json.loads(line) for line in path.read_text().splitlines()]
        head = lines[0]['conditions']
        key = (head['size'], head['threads'])
        conditions[key] = head
        for line in lines[1:]:
            entries.setdefault((head['size'], head['threads'], line['entry']), []).append(line)
    return conditions, entries


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    import csv

    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with open(path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def report(root: Path) -> None:
    """Write under `ROOT/report/`: `models.csv` (counts per model), `conditions.csv` (per job), `decode.csv`
    (ms per token and tokens per second by range of positions), `curve.csv` (ms per token by bin of `BINS`
    positions), `prompt.csv` (time to the first token by prompt), `grid.csv` (composed end-to-end time and tokens per
    second over prompt and generated tokens, per rep composed then summarised), `generate.csv` (greedy generation
    measured end to end against the composition), `crossover.csv` (per prompt, the generated count from which each
    RWKV-7 entry finishes before the Llama entry of the same size, graph and threads, by medians and by the whole
    spread), `memory.csv`."""
    out = root / 'report'
    models = []
    for path in sorted((root / 'models').glob('*/info.json')):
        info = json.loads(path.read_text())
        models.append({k: info[k] for k in ('name', 'size', 'weights', 'trained_parameters', 'stored_parameters')}
                      | {f'macs_t{t}': v for t, v in info['macs_per_token'].items()}
                      | {f'mb_{k}': round(v, 2) for k, v in info['file_mb'].items()})  # fmt: skip
    write_csv(out / 'models.csv', models)
    conditions, entries = load_raw(root)
    write_csv(out / 'conditions.csv', [
        {'size': s, 'threads': t, 'cpu': c['start']['cpu'], 'affinity': ' '.join(map(str, c['start']['affinity'])),
         'load_start': c['start']['load_1min'], 'load_end': c['end']['load_1min'], 'reps': c['reps'],
         'seconds': round(c['seconds']), **c['versions']}
        for (s, t), c in sorted(conditions.items())
    ])  # fmt: skip
    decode, curve, prompts, grid, generated, cross = [], [], [], [], [], []
    token_times: dict[tuple[str, int, str], list[list[float]]] = {}
    prompt_times: dict[tuple[str, int, str], list[dict[str, float]]] = {}
    for (size, threads, entry), rows in sorted(entries.items()):
        name, graph, mode = entry.split('|')
        base = {'size': size, 'threads': threads, 'name': name, 'graph': graph, 'mode': mode}
        prompt_times[(size, threads, entry)] = [r['prompt_s'] for r in rows]
        for p in PROMPTS:
            ms = [1000 * r['prompt_s'][str(p)] for r in rows]
            prompts.append(base | dict(zip(('ttft_ms', 'ttft_ms_min', 'ttft_ms_max'), summary(ms), strict=True))
                           | {'prompt': p})  # fmt: skip
        if mode == 'chunk':
            continue
        token_times[(size, threads, f'{name}|{graph}')] = [r['token_s'] for r in rows]
        for label, (low, high) in RANGES.items():
            for kind in ('step_s', 'token_s'):
                ms = [1000 * statistics.fmean(r[kind][low:high]) for r in rows]
                median, lo, hi = summary(ms)
                decode.append(base | {'range': label, 'time': kind.removesuffix('_s'), 'ms_per_token': median,
                                      'ms_min': lo, 'ms_max': hi, 'tokens_per_s': 1000 / median})  # fmt: skip
        for start in range(0, CONTEXT, BINS):
            ms = [1000 * statistics.fmean(r['token_s'][start : start + BINS]) for r in rows]
            curve.append(base | {'position': start, 'ms_per_token': summary(ms)[0]})
    for (size, threads, entry), rows in sorted(entries.items()):
        name, graph, mode = entry.split('|')
        decode_rows = token_times[(size, threads, f'{name}|{graph}')]
        reps = list(zip(prompt_times[(size, threads, entry)], decode_rows, strict=True))
        base = {'size': size, 'threads': threads, 'name': name, 'graph': graph, 'mode': mode}
        for p, g in grid_cells():
            seconds = [composed(pr[str(p)], tok, p, g) for pr, tok in reps]
            median, lo, hi = summary(seconds)
            grid.append(base | {'prompt': p, 'generated': g, 'ms': 1000 * median, 'ms_min': 1000 * lo,
                                'ms_max': 1000 * hi, 'tokens_per_s': g / median})  # fmt: skip
        for row in rows:
            for cell, (ttft, total) in row.get('generate_s', {}).items():
                p, g = map(int, cell.split('_'))
                generated.append(base | {'rep': row['rep'], 'prompt': p, 'generated': g, 'measured_ms': 1000 * total,
                                         'composed_ms': 1000 * composed(row['prompt_s'][str(p)],
                                                                        decode_rows[row['rep']], p, g)})  # fmt: skip
    for (size, threads, entry), rows in sorted(entries.items()):
        name, graph, mode = entry.split('|')
        if name.startswith('llama') or name.endswith('-random'):
            continue
        llama = f'llama|{graph}|call'
        if (size, threads, llama) not in entries:
            continue
        mine = list(zip(prompt_times[(size, threads, entry)], token_times[(size, threads, f'{name}|{graph}')],
                        strict=True))  # fmt: skip
        theirs = list(zip(prompt_times[(size, threads, llama)], token_times[(size, threads, f'llama|{graph}')],
                          strict=True))  # fmt: skip
        for p in PROMPTS:
            ours = np.stack([composed_curve(pr[str(p)], tok, p) for pr, tok in mine])
            llama_curves = np.stack([composed_curve(pr[str(p)], tok, p) for pr, tok in theirs])
            ours_median, llama_median = np.median(ours, 0), np.median(llama_curves, 0)
            cross.append({'size': size, 'threads': threads, 'name': name, 'graph': graph, 'mode': mode, 'prompt': p,
                          'faster_from_g_median': wins_from(ours_median, llama_median),
                          'faster_from_g_spread': wins_from(ours.max(0), llama_curves.min(0)),
                          'llama_faster_until_g_spread': wins_until(llama_curves.max(0), ours.min(0)),
                          'llama_over_ours_g16': llama_median[15] / ours_median[15] if CONTEXT - p >= 16 else None,
                          'llama_over_ours_fill': llama_median[-1] / ours_median[-1]})  # fmt: skip
    for path, rows in (('decode', decode), ('curve', curve), ('prompt', prompts), ('grid', grid),
                       ('generate', generated), ('crossover', cross)):  # fmt: skip
        if rows:
            write_csv(out / f'{path}.csv', rows)
    for name in ('memory', 'tables'):
        found = [
            row for path in sorted((root / 'raw').glob(f'{name}_S*.json')) for row in json.loads(path.read_text())
        ]
        write_csv(out / f'{name}.csv', found)


# --- command -------------------------------------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest='command', required=True)
    b = commands.add_parser('build')
    b.add_argument('root', type=Path)
    b.add_argument('--size', choices=SIZES, required=True)
    b.add_argument('--template', nargs='+', required=True, help='model=RUN_DIR, a trained run of each model.')
    b.add_argument('--trained', nargs='*', default=[], help='model=RUN_DIR, trained weights at this size.')
    b.add_argument('--random_twin', nargs='*', default=[], choices=MODELS, help='Also a random-weight copy.')
    b.add_argument('--tokenizer', required=True)
    b.add_argument('--data', required=True)
    b.add_argument('--check_blocks', type=int, default=4)
    t = commands.add_parser('time')
    t.add_argument('root', type=Path)
    t.add_argument('--size', choices=SIZES, required=True)
    t.add_argument('--threads', type=int, required=True)
    t.add_argument('--reps', type=int, default=5)
    t.add_argument('--load_limit', type=float, default=1.0)
    t.add_argument('--data', required=True)
    t.add_argument('--names', nargs='*', default=[], help='Time these models only (default: all of the size).')
    t.add_argument('--graphs', nargs='+', choices=GRAPHS, default=list(GRAPHS))
    t.add_argument('--tag', default='', help='Write to raw-<tag>/, which the report does not read.')
    m = commands.add_parser('memory')
    m.add_argument('root', type=Path)
    m.add_argument('--size', choices=SIZES, required=True)
    m.add_argument('--data', required=True)
    tb = commands.add_parser('tables')
    tb.add_argument('root', type=Path)
    tb.add_argument('--size', choices=SIZES, required=True)
    tb.add_argument('--data', required=True)
    tb.add_argument('--blocks', type=int, default=64)
    c = commands.add_parser('compute')
    c.add_argument('root', type=Path)
    r = commands.add_parser('report')
    r.add_argument('root', type=Path)
    args = parser.parse_args(argv)
    if args.command == 'build':
        build(args)
    elif args.command == 'time':
        time_command(args)
    elif args.command == 'memory':
        memory_command(args)
    elif args.command == 'compute':
        compute_command(args)
    elif args.command == 'tables':
        tables_command(args)
    else:
        report(args.root)


if __name__ == '__main__':
    main()
