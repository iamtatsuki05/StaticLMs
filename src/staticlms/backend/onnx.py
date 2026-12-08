"""The `onnx` generation backend: a `StaticLMForCausalLM` exported to ONNX and run in ONNX Runtime."""

import copy
import json
import logging
import os
import shutil
import tempfile
from collections.abc import Callable
from importlib.metadata import version
from pathlib import Path, PurePosixPath
from typing import Any, Literal, Self, cast, get_args
from weakref import WeakSet

import httpx2
import numpy as np
import torch
from huggingface_hub import HfApi, hf_hub_download
from huggingface_hub.errors import LocalEntryNotFoundError, OfflineModeIsEnabled, RemoteEntryNotFoundError
from transformers import DynamicCache, GPT2Model
from transformers.models.gpt2.modeling_gpt2 import GPT2Block
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb

from staticlms.models.mixer_body.modeling_mixer_body import heads
from staticlms.models.static_lm import StaticLMForCausalLM
from staticlms.static_table import file_sha256

logger = logging.getLogger(__name__)

ONNX_OPSET = 20
"""ONNX opset version passed to `torch.onnx.export` for rotary and attention operators (supported by ONNX Runtime
1.20 and later)."""
ONNX_FORMAT = 2
"""The version of the inputs and outputs of an exported graph, which `export_config.json` records and `OnnxBackend`
checks. A file without it is of format 1, whose graph took and returned the whole cache at every step."""
ONNX_DIR = 'onnx'
ONNX_FILE_NAME = 'model.onnx'
EXPORT_CONFIG_NAME = 'export_config.json'
WEIGHTS_NAME = 'model.safetensors'
QUANTIZED_FROM_KEY = 'quantized_from_weights_sha256'
"""The metadata key of a quantized graph that records the SHA-256 of the weights it was quantized from."""
QUANTIZED_FORMAT_KEY = 'staticlm_graph_format'
"""The metadata key of a quantized graph that records the `ONNX_FORMAT` of the graph it was quantized from."""
QuantizedLayers = Literal['output', 'linear']
"""The matrices `export_dynamic_quantized_onnx_model` makes int8, and the `quantize` of the `onnx` backend."""
ScoredPositions = Literal['last', 'chosen']
"""The positions an exported step scores: the last new position, or those the caller names (`export_onnx_model`)."""
_CACHE_CHUNK = 64
# The largest difference between the export's scores and the model's that the export accepts, relative to the largest
# magnitude of a score. Exports that score as the model differed by 2e-6 or less; a setting the step does not read
# (a window, attention both ways) by 0.06 to 0.9.
_STEP_TOLERANCE = 1e-3
_INSTALL = "pip install 'staticlms[onnx]'"
# protobuf, which holds an ONNX graph, refuses a message of 2 GiB or more.
_MAX_ONNX_BYTES = 2**31
# The errors on which hf_hub_download answers from the cache: the Hub cannot be reached.
_HUB_UNREACHABLE = (httpx2.ConnectError, httpx2.TimeoutException, OfflineModeIsEnabled)


def _import_onnxruntime() -> Any:
    try:
        import onnxruntime
    except ImportError as e:
        raise ImportError(f"backend='onnx' needs onnxruntime: {_INSTALL}") from e
    return onnxruntime


def usable_cpus() -> int:
    """Return the number of CPUs this process may use (`os.sched_getaffinity` when available, else `os.cpu_count`)."""
    if hasattr(os, 'sched_getaffinity'):
        return len(os.sched_getaffinity(0))
    return os.cpu_count() or 1


def _intra_op_threads(num_threads: int | None) -> int:
    """The `intra_op_num_threads` for `num_threads`: `None` is the smaller of 4 and the CPUs this process may use.

    ONNX Runtime's own default (0) starts a thread per physical core of the machine and pins each to a core, which is
    slow when the process may use only some of the CPUs, as in a Slurm job or a container with a CPU set.
    """
    if num_threads is None:
        return min(4, usable_cpus())
    if num_threads < 0:
        raise ValueError(f'num_threads must be 0 or more, got {num_threads}')
    return num_threads


def _make_session_options(ort: Any, session_options: Any, num_threads: int | None) -> Any:
    """Validate `session_options` vs. `num_threads` and build default `ort.SessionOptions` when unset."""
    if session_options is not None and num_threads is not None:
        raise ValueError(
            'pass num_threads or session_options, not both: set intra_op_num_threads on the session options'
        )
    if session_options is None:
        session_options = ort.SessionOptions()
        session_options.intra_op_num_threads = _intra_op_threads(num_threads)
    return session_options


def _check_export_size_and_deps(model: StaticLMForCausalLM) -> None:
    """Verify ONNX exporter dependencies and that `model`'s float32 weights fit inside the 2 GiB protobuf limit."""
    for module in ('onnx', 'onnxscript', 'onnxruntime'):
        try:
            __import__(module)
        except ImportError as e:
            raise ImportError(f'exporting to ONNX needs {module}: {_INSTALL}') from e
    size = sum(
        t.numel() * (4 if t.is_floating_point() else t.element_size()) for t in (*model.parameters(), *model.buffers())
    )
    if size >= _MAX_ONNX_BYTES:
        raise ValueError(f'the model has {size} bytes of weights, more than an ONNX graph holds inline')


def _attend(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    past_key: torch.Tensor,
    past_value: torch.Tensor,
    past_bias: torch.Tensor,
    new_bias: torch.Tensor,
) -> torch.Tensor:
    """Attention of the new positions over the past ones and themselves, without joining the past and new keys.

    Args:
        query: `(B, heads, T, head size)`, already scaled.
        key, value: `(B, kv heads, T, head size)` of the new positions.
        past_key, past_value: `(B, kv heads, C, head size)` cache buffers, of which the first positions are filled.
        past_bias: `(B, 1, 1, C)`, or `(B, 1, 1, 1, C)` with fewer kv heads than heads: 0 where a row attends to
            a position of the buffers and minus infinity where it does not.
        new_bias: `(B, 1, T, T)`, or `(B, 1, 1, T, T)`: the same from each new position to each new position.

    Returns:
        `(B, T, heads * head size)` outputs.
    """
    groups = query.shape[1] // key.shape[1]
    if groups > 1:
        # Each kv head serves `groups` query heads in a row, as transformers' repeat_kv lays them out.
        query = query.unflatten(1, (key.shape[1], groups))
        past_key, past_value, key, value = (t.unsqueeze(2) for t in (past_key, past_value, key, value))
    scores = torch.cat(
        [query @ past_key.transpose(-1, -2) + past_bias, query @ key.transpose(-1, -2) + new_bias], dim=-1
    )
    probs = scores.softmax(dim=-1)
    capacity = past_key.shape[-2]
    out = probs[..., :capacity] @ past_value + probs[..., capacity:] @ value
    if groups > 1:
        out = out.flatten(1, 2)
    return out.transpose(1, 2).flatten(2)


def _conv1d(layer: Any, x: torch.Tensor) -> torch.Tensor:
    """GPT-2's `Conv1D` as a product over the last axis, which exports without the reshapes to and from 2-D."""
    return x @ layer.weight + layer.bias


def _short_conv(
    layer: Any, x: torch.Tensor, state: torch.Tensor, whole_window: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    """An LFM2 short convolution of the new positions `x` `(B, T, H)`, after the `(B, H, kernel - 1)` inputs of the
    positions before them in `state`; return its output and the inputs it leaves for the next step, or with
    `whole_window` all `kernel - 1 + T` inputs it convolved, from which the state after any new position is a slice."""
    gate, out_gate, inputs = layer.in_proj(x).transpose(-1, -2).chunk(3, dim=-2)
    window = torch.cat([state, gate * inputs], dim=-1)
    out = torch.nn.functional.conv1d(window, layer.conv.weight, layer.conv.bias, groups=window.shape[1])
    if whole_window:
        return layer.out_proj((out_gate * out).transpose(-1, -2)), window
    return layer.out_proj((out_gate * out).transpose(-1, -2)), window[:, :, window.shape[-1] - state.shape[-1] :]


def _layer_states(text_config: Any) -> list[tuple[str, ...]]:
    """The states each layer of the step takes and returns: the keys and values of an attention layer, the last inputs
    of an LFM2 short convolution."""
    if text_config.model_type == 'lfm2':
        return [('conv',) if kind == 'conv' else ('key', 'value') for kind in text_config.layer_types]
    return [('key', 'value')] * text_config.num_hidden_layers


def _cfg_attr(text_config: Any, name: str, default: Any = None) -> Any:
    if isinstance(text_config, dict):
        return text_config.get(name, default)
    return getattr(text_config, name, default)


def transformer_onnx_refusal(text_config: Any) -> str | None:
    """Why `export_onnx_model` does not export a Transformer of `text_config`, or `None` when it does."""
    model_type = _cfg_attr(text_config, 'model_type')
    if model_type == 'mixer_body':
        return (
            'OnnxBackend runs a Transformer; a mixer_body runs on RecurrentOnnxBackend, which '
            "StaticLMGenerator.from_pretrained(..., backend='onnx') picks for it"
        )
    if model_type not in ('gpt2', 'llama', 'lfm2'):
        return f'export_onnx_model exports a GPT-2, Llama or LFM2 Transformer, not {model_type!r}'
    layer_types = _cfg_attr(text_config, 'layer_types')
    if model_type == 'lfm2' and (layer_types is None or 'full_attention' not in layer_types):
        return (
            f'export_onnx_model does not export an LFM2 without an attention layer (layer_types: '
            f'{layer_types}): transformers cannot run it with a cache, against which the export is checked'
        )
    if _cfg_attr(text_config, 'add_cross_attention', False):
        return 'export_onnx_model does not export a GPT-2 with cross-attention (add_cross_attention)'
    # transformers reads these where it builds the attention mask and the cache, which the step replaces.
    unsupported = []
    is_causal = _cfg_attr(text_config, 'is_causal', True)
    if is_causal is False:
        unsupported.append(f'attends in both directions (is_causal: {is_causal})')
    sliding_window = _cfg_attr(text_config, 'sliding_window')
    if sliding_window is not None:
        unsupported.append(f'attends within a window (sliding_window: {sliding_window})')
    # The layers of an LFM2 are short convolutions or full attention.
    written = {'full_attention', 'conv'} if model_type == 'lfm2' else {'full_attention'}
    if layer_types is not None and not set(layer_types) <= written:
        unsupported.append(f'attends within a window (layer_types: {layer_types})')
    if (_cfg_attr(text_config, 'rope_parameters') or {}).get('rope_type') == 'dynamic':
        unsupported.append(
            "uses a rotary embedding of rope_type 'dynamic', whose frequencies change with the input's length"
        )
    if unsupported:
        return (
            f'export_onnx_model writes a step of full causal attention, but the Transformer {"; ".join(unsupported)}'
        )
    return None


def _check_step_refusal(text_config: Any) -> None:
    refusal = transformer_onnx_refusal(text_config)
    if refusal is not None:
        if getattr(text_config, 'model_type', None) == 'mixer_body':
            raise ValueError(refusal)
        raise ValueError(f'{refusal}; run this model with the torch backend')


class _Step(torch.nn.Module):
    """The model's forward over flat tensors, as an exported graph takes them: the next-token scores of the last
    position and the keys and values of the new positions, attending over cache buffers that the caller fills. An
    LFM2 short convolution takes the last inputs of the positions before and returns those after the new positions.

    `_DecodeStep` and `_ChosenStep` are its two graphs: the latter takes `score_positions` `(B, K)`, indices among
    the new positions, after `new_bias`, and returns the `(B, K, V)` scores at them; each LFM2 short convolution
    returns every input it convolved, `(B, H, kernel - 1 + T)`, so that the caller can keep the state after any new
    position.

    Written out for the GPT-2, Llama and LFM2 Transformers, from their own modules, so that the graph reads the past
    keys and values where they lie: the traced transformers forward joins them with the new ones and transposes them,
    a copy of the whole cache at every step.

    Raises:
        ValueError: The Transformer is not GPT-2, Llama or LFM2, is an LFM2 without an attention layer or a GPT-2
            with cross-attention, attends in both directions or within a window, or uses a rotary embedding of
            rope_type 'dynamic'.
    """

    def __init__(self, model: StaticLMForCausalLM, chosen: bool) -> None:
        super().__init__()
        _check_step_refusal(model.config.get_text_config())
        self.model = model
        self.chosen = chosen

    def _scored(self, x: torch.Tensor, positions: torch.Tensor | None) -> torch.Tensor:
        """The states of `x` `(B, T, H)` that are scored: the last, or those at `positions`."""
        if positions is None:
            return x[:, -1:]
        return torch.gather(x, 1, positions.unsqueeze(-1).expand(-1, -1, x.shape[-1]))

    def _step(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        past_bias: torch.Tensor,
        new_bias: torch.Tensor,
        positions: torch.Tensor | None,
        past: tuple[torch.Tensor, ...],
    ) -> tuple[torch.Tensor, ...]:
        body = self.model.model
        x = body.input_embedding(input_ids, body.input_table)
        text = body.text_model
        new: list[torch.Tensor] = []
        # Broadcast over the heads, and over the query heads of each kv head when there are fewer kv heads.
        past_bias, new_bias = past_bias[:, None, None], new_bias[:, None]
        if getattr(text.config, 'num_key_value_heads', None) not in (None, text.config.num_attention_heads):
            past_bias, new_bias = past_bias[:, None], new_bias[:, None]
        if isinstance(text, GPT2Model):
            x = x + text.wpe(position_ids)
            for block, past_key, past_value in zip(cast(list[GPT2Block], text.h), past[::2], past[1::2], strict=True):
                attn = block.attn
                query, key, value = (
                    heads(t, attn.head_dim) for t in _conv1d(attn.c_attn, block.ln_1(x)).split(attn.split_size, -1)
                )
                out = _attend(query * attn.scaling, key, value, past_key, past_value, past_bias, new_bias)
                x = x + _conv1d(attn.c_proj, out)
                mlp = block.mlp
                x = x + _conv1d(mlp.c_proj, mlp.act(_conv1d(mlp.c_fc, block.ln_2(x))))
                new += [key, value]
            x = text.ln_f(self._scored(x, positions))
        elif text.config.model_type == 'lfm2':
            cos, sin = text.rotary_emb(x, position_ids)
            states = iter(past)
            for layer in text.layers:
                h = layer.operator_norm(x)
                if not layer.is_attention_layer:
                    out, state = _short_conv(layer.conv, h, next(states), self.chosen)
                    x = x + out
                    new.append(state)
                else:
                    attn = layer.self_attn
                    query, key = (
                        norm(heads(p(h), attn.head_dim))
                        for p, norm in ((attn.q_proj, attn.q_layernorm), (attn.k_proj, attn.k_layernorm))
                    )
                    value = heads(attn.v_proj(h), attn.head_dim)
                    query, key = apply_rotary_pos_emb(query, key, cos, sin)
                    out = _attend(query * attn.scaling, key, value, next(states), next(states), past_bias, new_bias)
                    x = x + attn.out_proj(out)
                    new += [key, value]
                x = x + layer.feed_forward(layer.ffn_norm(x))
            x = text.embedding_norm(self._scored(x, positions))
        else:
            cos, sin = text.rotary_emb(x, position_ids)
            for layer, past_key, past_value in zip(text.layers, past[::2], past[1::2], strict=True):
                attn = layer.self_attn
                h = layer.input_layernorm(x)
                query, key, value = (heads(p(h), attn.head_dim) for p in (attn.q_proj, attn.k_proj, attn.v_proj))
                query, key = apply_rotary_pos_emb(query, key, cos, sin)
                x = x + attn.o_proj(
                    _attend(query * attn.scaling, key, value, past_key, past_value, past_bias, new_bias)
                )
                x = x + layer.mlp(layer.post_attention_layernorm(x))
                new += [key, value]
            x = text.norm(self._scored(x, positions))
        logits = self.model.lm_head(x, self.model.output_table)
        return (logits if self.chosen else logits[:, -1], *new)


class _DecodeStep(_Step):
    """The step that scores the last new position (`export_onnx_model(..., scores='last')`)."""

    def __init__(self, model: StaticLMForCausalLM) -> None:
        super().__init__(model, chosen=False)

    def forward(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        past_bias: torch.Tensor,
        new_bias: torch.Tensor,
        *past: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        return self._step(input_ids, position_ids, past_bias, new_bias, None, past)


class _ChosenStep(_Step):
    """The step that scores the positions `score_positions` names (`export_onnx_model(..., scores='chosen')`)."""

    def __init__(self, model: StaticLMForCausalLM) -> None:
        super().__init__(model, chosen=True)

    def forward(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        past_bias: torch.Tensor,
        new_bias: torch.Tensor,
        score_positions: torch.Tensor,
        *past: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        return self._step(input_ids, position_ids, past_bias, new_bias, score_positions, past)


def _check_step(model: StaticLMForCausalLM, path: Path) -> None:
    """Verify that the exported graph at `path` matches `model`'s cached forward pass within `_STEP_TOLERANCE`.

    Tests a batch of 2 sequences with a 62-token prompt followed by 4 single-token steps so the KV cache grows past its
    first 64-position chunk (or fewer when `max_position_embeddings` is smaller). Graphs exported with
    `scores='chosen'` are checked at every input position. Catches unsupported Transformer config flags that the step
    graph ignores.

    Raises:
        ValueError: If any logit differs by more than `_STEP_TOLERANCE` times the largest logit magnitude (floor `1.0`).
    """
    ort = _import_onnxruntime()
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    backend = OnnxBackend(ort.InferenceSession(str(path), options, providers=['CPUExecutionProvider']))
    limit = getattr(model.config.get_text_config(), 'max_position_embeddings', None)
    length = _CACHE_CHUNK + 2 if limit is None else min(_CACHE_CHUNK + 2, limit)
    ids = torch.randint(0, model.config.vocab_size, (2, length), generator=torch.Generator().manual_seed(0))
    positions = torch.arange(length).expand(2, -1)
    cache = DynamicCache(config=model.config)
    worst, largest = 0.0, 1.0
    prompt = max(1, length - 4)
    for start, end in ((0, prompt), *((i, i + 1) for i in range(prompt, length))):
        with torch.no_grad():
            out = model(ids[:, start:end], position_ids=positions[:, start:end], cache=cache, use_cache=True)
        if backend.scores_chosen:
            expected = out.logits.numpy()
            every = np.broadcast_to(np.arange(end - start), (2, end - start))
            scores = backend.score(ids[:, start:end].numpy(), positions[:, start:end].numpy(), positions=every)
        else:
            expected = out.logits[:, -1].numpy()
            scores = backend.logits(ids[:, start:end].numpy(), positions[:, start:end].numpy())
        worst = max(worst, float(np.abs(scores - expected).max()))
        largest = max(largest, float(np.abs(expected).max()))
    # Written so that a NaN difference fails too.
    if not worst <= _STEP_TOLERANCE * largest:
        raise ValueError(
            f'the exported step scores differ from the model by up to {worst:.3g} (largest score {largest:.3g}), '
            'which a setting of the Transformer that the step does not read can cause; run this model with the '
            'torch backend'
        )


def _quantized_file(layers: QuantizedLayers) -> str:
    return f'{ONNX_DIR}/model_qint8_{layers}.onnx'


def _cache_names(prefix: str, states: list[tuple[str, ...]]) -> list[str]:
    return [f'{prefix}.{layer}.{kind}' for layer, kinds in enumerate(states) for kind in kinds]


_OWNED_FOR_EXPORT: WeakSet[StaticLMForCausalLM] = WeakSet()


def _load_for_export(
    model_name_or_path: str, revision: str | None = None, token: str | bool | None = None
) -> StaticLMForCausalLM:
    model = StaticLMForCausalLM.from_pretrained(
        model_name_or_path, revision=revision, token=token, dtype=torch.float32
    )
    if isinstance(model, StaticLMForCausalLM):
        _OWNED_FOR_EXPORT.add(model)
    return model


def _cpu_float_model(model: StaticLMForCausalLM) -> StaticLMForCausalLM:
    """Prepare `model` on CPU in `float32` eval mode; copies caller-owned models directly to CPU `float32` via a seeded
    `deepcopy` memo so shared weights stay aliased without duplicating accelerator VRAM, while reusing models loaded by
    `_load_for_export` in place."""
    if model in _OWNED_FOR_EXPORT:
        _OWNED_FOR_EXPORT.discard(model)
        return model.cpu().float().eval()
    memo: dict[int, Any] = {}
    for module in model.modules():
        for parameter in module._parameters.values():
            if parameter is not None and id(parameter) not in memo:
                dtype = torch.float32 if parameter.is_floating_point() else parameter.dtype
                memo[id(parameter)] = torch.nn.Parameter(
                    parameter.detach().to(device='cpu', dtype=dtype), requires_grad=parameter.requires_grad
                )
        for buffer in module._buffers.values():
            if buffer is not None and id(buffer) not in memo:
                dtype = torch.float32 if buffer.is_floating_point() else buffer.dtype
                memo[id(buffer)] = buffer.detach().to(device='cpu', dtype=dtype)
    return copy.deepcopy(model, memo).float().eval()


def _export(
    model: StaticLMForCausalLM, directory: Path, weights_sha256: str | None, scores: ScoredPositions = 'last'
) -> Path:
    """Write `onnx/model.onnx` and `onnx/export_config.json` of `model` under `directory`; return the model's path.

    The float32 graph uses dynamic batch, sequence, and cache buffer dimensions so one graph handles both prompt
    prefill and single-token decode. `weights_sha256` records the SHA-256 of `model.safetensors`, and `scores` selects
    which positions the graph scores (`_Step`).
    """
    _check_export_size_and_deps(model)
    _check_step_refusal(model.config.get_text_config())
    model = _cpu_float_model(model)
    step = (_ChosenStep(model) if scores == 'chosen' else _DecodeStep(model)).eval()
    text_config = model.config.get_text_config()
    states = _layer_states(text_config)
    kv_heads = getattr(text_config, 'num_key_value_heads', None) or text_config.num_attention_heads
    head_dim = getattr(text_config, 'head_dim', None) or text_config.hidden_size // text_config.num_attention_heads
    chosen = ['score_positions'] if scores == 'chosen' else []
    input_names = ['input_ids', 'position_ids', 'past_bias', 'new_bias', *chosen, *_cache_names('past', states)]
    output_names = ['logits', *_cache_names('new', states)]
    batch, sequence, capacity = (torch.export.Dim(name) for name in ('batch', 'sequence', 'capacity'))
    tokens = {0: batch, 1: sequence}
    kinds = [kind for layer in states for kind in layer]
    caches = tuple({0: batch} if kind == 'conv' else {0: batch, 2: capacity} for kind in kinds)
    biases = ({0: batch, 1: capacity}, {0: batch, 1: sequence, 2: sequence})
    scored = ({0: batch, 1: torch.export.Dim('scored')},) if chosen else ()
    dynamic_shapes = (tokens, tokens, *biases, *scored, caches)
    # Example shapes of 2, 3 and 4: torch.export fixes a dimension it sees as 0 or 1, or equal to another.
    past = [
        torch.zeros(2, text_config.hidden_size, text_config.conv_L_cache - 1)
        if kind == 'conv'
        else torch.zeros(2, kv_heads, 4, head_dim)
        for kind in kinds
    ]
    example = (
        torch.zeros(2, 3, dtype=torch.long),
        torch.tensor([[2, 3, 4]] * 2),
        torch.tensor([[0.0, 0.0, -torch.inf, -torch.inf]] * 2),
        torch.full((2, 3, 3), -torch.inf).triu(1),
        # 5 scored positions, a count no other dimension of the example has.
        *([torch.tensor([[0, 1, 2, 2, 1]] * 2)] if chosen else []),
        *past,
    )
    with torch.no_grad():
        program = torch.onnx.export(
            step,
            example,
            dynamo=True,
            opset_version=ONNX_OPSET,
            input_names=input_names,
            output_names=output_names,
            dynamic_shapes=dynamic_shapes,
            external_data=False,
            verbose=False,
        )
    assert program is not None
    onnx_dir = directory / ONNX_DIR
    path = onnx_dir / ONNX_FILE_NAME
    with tempfile.TemporaryDirectory() as scratch:
        unchecked = Path(scratch) / ONNX_FILE_NAME
        program.save(str(unchecked))
        _check_step(model, unchecked)
        onnx_dir.mkdir(parents=True, exist_ok=True)
        shutil.move(unchecked, path)
    export_config = {
        'format': ONNX_FORMAT,
        'opset': ONNX_OPSET,
        'torch': torch.__version__,
        'onnx': version('onnx'),
        'onnxscript': version('onnxscript'),
        'onnxruntime': version('onnxruntime'),
        'input_names': input_names,
        'output_names': output_names,
        'weights_sha256': weights_sha256,
    }
    (onnx_dir / EXPORT_CONFIG_NAME).write_text(json.dumps(export_config, indent=2) + '\n')
    return path


def export_onnx_model(
    model_name_or_path: str, push_to_hub: bool = False, create_pr: bool = False, *, scores: ScoredPositions = 'last'
) -> None:
    """Export a saved `StaticLMForCausalLM` checkpoint to `onnx/model.onnx` and `onnx/export_config.json` for
    `StaticLMGenerator.from_pretrained(..., backend='onnx')`.

    For RWKV-7 (`mixer_body`) checkpoints, exports the four recurrent graphs (`step.onnx`, `body_step.onnx`,
    `chunk_64.onnx`, and `chunk_16.onnx`) sharing a deduplicated `weights.bin` file (`scores='last'` only). Verifies
    exported outputs against PyTorch forward passes before saving.

    Args:
        model_name_or_path (`str`):
            Local `save_pretrained` directory where `onnx/` is written, or (when `push_to_hub=True`) a Hugging Face Hub
            repository ID to upload `onnx/` into.
        push_to_hub (`bool`, *optional*, defaults to `False`):
            Export in a temporary directory and upload `onnx/` to the Hub repository `model_name_or_path`.
        create_pr (`bool`, *optional*, defaults to `False`):
            Open a pull request on `model_name_or_path` when `push_to_hub=True`.
        scores (`Literal['last', 'chosen']`, *optional*, defaults to `'last'`):
            Positions scored by the exported Transformer graph. `'last'` scores only the final input position.
            `'chosen'` adds a `score_positions` input (`(B, K)` indices within the new tokens) and returns full
            short-convolution windows so `OnnxBackend.score` can score arbitrary positions and commit a prefix of new
            tokens (for speculative or block decoding). Both graph variants work with `StaticLMGenerator`.

    Raises:
        ValueError: If `scores` is invalid; if `model_name_or_path` is not a local directory when `push_to_hub=False`,
            or `create_pr=True` without `push_to_hub=True`; if `model.safetensors` is missing or weights reach 2 GiB;
            if the backbone is unsupported (supported: GPT-2 without cross-attention, Llama, or LFM2 with at least one
            attention layer, each causal with full attention and no dynamic RoPE, plus `mixer_body` with `rwkv7` mixers
            and `scores='last'`); or if exported logits diverge from PyTorch beyond `_STEP_TOLERANCE`.
        ImportError: If `onnx`, `onnxscript`, or `onnxruntime` is not installed (`pip install 'staticlms[onnx]'`).
    """
    if scores not in get_args(ScoredPositions):
        raise ValueError(f"scores must be 'last' or 'chosen', not {scores!r}")
    from staticlms.backend import onnx_family

    def write(directory: Path) -> None:
        weights_sha256 = _weights_sha256(model_name_or_path, None, None)
        model = _load_for_export(model_name_or_path)
        onnx_family(model.config).export(model, directory, weights_sha256, scores)

    _write_or_push(model_name_or_path, push_to_hub, create_pr, write, 'Add the model exported to ONNX')


def _write_or_push(
    model_name_or_path: str, push_to_hub: bool, create_pr: bool, write: Callable[[Path], object], commit_message: str
) -> None:
    """Run `write` to populate `onnx/` in a local directory or upload it from a temporary directory when `push_to_hub`
    is set.

    Raises:
        ValueError: Without `push_to_hub`, `model_name_or_path` is not a local directory, or `create_pr` is set.
    """
    if not push_to_hub:
        if create_pr:
            raise ValueError('create_pr needs push_to_hub=True')
        if not Path(model_name_or_path).is_dir():
            raise ValueError(
                f'{model_name_or_path!r} is not a local directory; to export a Hub model, pass push_to_hub=True'
            )
        write(Path(model_name_or_path))
        return
    with tempfile.TemporaryDirectory() as directory:
        write(Path(directory))
        HfApi().upload_folder(
            repo_id=model_name_or_path,
            folder_path=Path(directory) / ONNX_DIR,
            path_in_repo=ONNX_DIR,
            commit_message=commit_message,
            create_pr=create_pr,
        )


def _download(model_name_or_path: str, file_name: str, revision: str | None, token: str | bool | None) -> Path:
    if Path(model_name_or_path).is_dir():
        path = Path(model_name_or_path) / file_name
        if not path.is_file():
            raise FileNotFoundError(path)
        return path
    return Path(hf_hub_download(model_name_or_path, file_name, revision=revision, token=token))


def _optional_file(
    model_name_or_path: str, file_name: str, revision: str | None, token: str | bool | None
) -> Path | None:
    """Return the path from `_download`, or `None` when the model does not contain `file_name`.

    Raises:
        LocalEntryNotFoundError: If the file is missing from the Hub cache and the Hub cannot be reached.
    """
    try:
        return _download(model_name_or_path, file_name, revision, token)
    # First: LocalEntryNotFoundError is also a FileNotFoundError.
    except LocalEntryNotFoundError:
        raise
    except (FileNotFoundError, RemoteEntryNotFoundError):
        return None


def _weights_sha256(model_name_or_path: str, revision: str | None, token: str | bool | None) -> str:
    """The SHA-256 of the model's `model.safetensors`, read from the Hub cache for a Hub repository.

    Raises:
        ValueError: The model has no `model.safetensors`.
    """
    weights = _optional_file(model_name_or_path, WEIGHTS_NAME, revision, token)
    if weights is None:
        raise ValueError(f'{model_name_or_path!r} has no {WEIGHTS_NAME}, whose hash the export records')
    return file_sha256(weights)


def _find_onnx_file(
    model_name_or_path: str, file_name: str, revision: str | None, token: str | bool | None
) -> str | None:
    """The path in the model's files of `file_name` under the root, else under `onnx/`, as sentence-transformers looks;
    `None` if neither exists.

    Raises:
        LocalEntryNotFoundError: Neither is in the Hub cache and the Hub cannot be reached, so whether they exist is
            unknown.
    """
    unreachable: LocalEntryNotFoundError | None = None
    for candidate in (file_name, f'{ONNX_DIR}/{file_name}'):
        try:
            if _optional_file(model_name_or_path, candidate, revision, token) is not None:
                return candidate
        except LocalEntryNotFoundError as e:
            unreachable = e
    if unreachable is not None:
        raise unreachable
    return None


def _hub_weights_sha256(model_name_or_path: str, revision: str | None, token: str | bool | None) -> str | None:
    """The SHA-256 the Hub records for the repository's `model.safetensors`, without downloading it; `None` when the
    Hub cannot be reached, or the repository has no such file in Git LFS."""
    try:
        files = HfApi().get_paths_info(model_name_or_path, [WEIGHTS_NAME], revision=revision, token=token)
    except _HUB_UNREACHABLE:
        return None
    lfs = getattr(files[0], 'lfs', None) if files else None
    return lfs.sha256 if lfs is not None else None


def _check_export_config(
    model_name_or_path: str,
    onnx_file: str,
    revision: str | None,
    token: str | bool | None,
    graph_format: int | str = ONNX_FORMAT,
) -> dict[str, Any]:
    """Refuse an ONNX file whose `export_config.json` is missing, names another graph format than `graph_format` or
    another opset, or records other weights than the model's `model.safetensors`; return the config.

    Raises:
        ValueError: As above.
    """
    redo = (
        'export it again with export_onnx_model, and quantize it again with export_dynamic_quantized_onnx_model if it '
        'is a quantized file; or pass model_kwargs={"export": True} to export the float model in memory'
    )
    config_file = str(PurePosixPath(onnx_file).parent / EXPORT_CONFIG_NAME)
    config_path = _optional_file(model_name_or_path, config_file, revision, token)
    if config_path is None:
        raise ValueError(f'{onnx_file!r} in {model_name_or_path!r} has no {config_file!r}; {redo}')
    config = json.loads(config_path.read_text())
    if config.get('format') != graph_format:
        raise ValueError(
            f'{onnx_file!r} in {model_name_or_path!r} has the graph format {config.get("format", 1)}, which this '
            f'version of StaticLMs does not run for this model (it runs format {graph_format}); {redo}'
        )
    if config.get('opset') != ONNX_OPSET:
        raise ValueError(
            f'{onnx_file!r} in {model_name_or_path!r} is at opset {config.get("opset")}, not {ONNX_OPSET}; {redo}'
        )
    if Path(model_name_or_path).is_dir():
        weights = Path(model_name_or_path) / WEIGHTS_NAME
        current = file_sha256(weights) if weights.is_file() else None
    else:
        current = _hub_weights_sha256(model_name_or_path, revision, token)
    if current is not None and current != config.get('weights_sha256'):
        raise ValueError(
            f'{onnx_file!r} in {model_name_or_path!r} was exported from other weights than its {WEIGHTS_NAME} '
            f'(SHA-256 {config.get("weights_sha256")}, now {current}); {redo}'
        )
    return config


def _graph_states(names: list[str]) -> list[tuple[str, ...]] | None:
    """The states of each layer that the cache inputs `names` of a graph list, as `_layer_states` gives them; `None`
    when they are not those of a graph that `export_onnx_model` writes."""
    states: list[tuple[str, ...]] = []
    for name in names:
        prefix, _, kind = name.rpartition('.')
        if states and prefix == f'past.{len(states) - 1}' and states[-1] == ('key',) and kind == 'value':
            states[-1] = ('key', 'value')
        elif prefix == f'past.{len(states)}' and kind in ('key', 'conv'):
            states.append((kind,))
        else:
            return None
    return states if ('key',) not in states else None


class OnnxBackend:
    """ONNX Runtime inference backend for Transformer-based `StaticLMForCausalLM` checkpoints.

    Maintains attention key/value cache buffers and LFM2 short-convolution states as NumPy arrays across steps.

    Args:
        session (`onnxruntime.InferenceSession`):
            Session loaded from an `export_onnx_model` graph (`scores='last'` or `scores='chosen'`).
    """

    def __init__(self, session: Any) -> None:
        self.session = session
        inputs = session.get_inputs()
        names = [i.name for i in inputs]
        outputs = [o.name for o in session.get_outputs()]
        self.scores_chosen = names[4:5] == ['score_positions']
        """Whether the graph accepts `score_positions` (`export_onnx_model(..., scores='chosen')`)."""
        first = 5 if self.scores_chosen else 4
        states = _graph_states(names[first:])
        if (
            states is None
            or names[:4] != ['input_ids', 'position_ids', 'past_bias', 'new_bias']
            or outputs != ['logits', *_cache_names('new', states)]
        ):
            raise ValueError(
                f'the ONNX graph has the inputs {names} and the outputs {outputs}, not those of a graph that '
                'export_onnx_model writes'
            )
        self._past_names = names[first:]
        # The shape of each state after the batch: (kv heads, 0, head size) of an empty cache buffer, whose shape is
        # (batch, kv heads, capacity, head size); (width, kernel - 1) of the inputs a short convolution keeps.
        self._past_shapes = [
            (i.shape[1], i.shape[2]) if i.name.endswith('.conv') else (i.shape[1], 0, i.shape[3])
            for i in inputs[first:]
        ]
        self._conv = [name.endswith('.conv') for name in self._past_names]
        self._past: list[np.ndarray] | None = None
        # (batch, capacity): 0 where a row attends to a position of the buffers, minus infinity where it does not.
        self._bias = np.zeros((0, 0), dtype=np.float32)
        self._length = 0

    @property
    def num_threads(self) -> int:
        """Intra-op thread count configured on the ONNX Runtime session."""
        return int(self.session.get_session_options().intra_op_num_threads)

    @classmethod
    def from_pretrained(
        cls,
        model_name_or_path: str,
        *,
        revision: str | None = None,
        token: str | bool | None = None,
        file_name: str = ONNX_FILE_NAME,
        quantize: QuantizedLayers | None = None,
        provider: str = 'CPUExecutionProvider',
        provider_options: dict[str, Any] | None = None,
        session_options: Any = None,
        export: bool = False,
        num_threads: int | None = None,
    ) -> Self:
        """Load an exported ONNX graph into an ONNX Runtime session, exporting in memory if none is saved.

        Args:
            model_name_or_path (`str`):
                Local directory or Hugging Face Hub repository ID.
            revision (`str`, *optional*):
                Hub branch, tag, or commit hash.
            token (`str` or `bool`, *optional*):
                Hugging Face authentication token.
            file_name (`str`, *optional*, defaults to `'model.onnx'`):
                ONNX file name, searched at the repository root and then under `onnx/`.
            quantize (`Literal['output', 'linear']`, *optional*):
                Load `onnx/model_qint8_<quantize>.onnx` produced by `export_dynamic_quantized_onnx_model(...,
                layers=quantize)`. When missing, exports (if needed) and quantizes in a temporary directory with a
                warning showing how to save the file, without modifying the model directory or Hub cache.
            provider (`str`, *optional*, defaults to `'CPUExecutionProvider'`):
                ONNX Runtime execution provider.
            provider_options (`dict[str, Any]`, *optional*):
                Execution provider options forwarded to ONNX Runtime.
            session_options (`onnxruntime.SessionOptions`, *optional*):
                Custom `SessionOptions` passed directly to ONNX Runtime without overriding `intra_op_num_threads`
                (cannot be combined with `num_threads`).
            export (`bool`, *optional*, defaults to `False`):
                Re-export from PyTorch weights in a temporary directory even when an ONNX file exists (and quantize it
                when `quantize` is set). When `False`, missing `onnx/model.onnx` or `quantize` files are built on the
                fly with a warning, whereas any other missing custom `file_name` raises `FileNotFoundError`.
            num_threads (`int`, *optional*):
                ONNX Runtime `intra_op_num_threads`. `None` uses `min(4, available_cpus)`; `0` uses ONNX Runtime's
                default (one thread pinned to each physical core).

        Raises:
            ImportError: If `onnxruntime` (or `onnx` / `onnxscript` when exporting) is not installed.
            ValueError: If `num_threads` is negative or combined with `session_options`; if `quantize` is invalid or
                `quantize` / `export` is combined with a non-default `file_name`; if `export_config.json` is missing or
                mismatches the graph format (`ONNX_FORMAT`), opset, `model.safetensors` SHA-256 (checked on a Hub
                repository only when the Hub can be reached), or quantized graph metadata; if the graph's inputs and
                outputs are not those of an exported graph; or if on-the-fly export rejects the model.
            FileNotFoundError: If a custom `file_name` is missing and `export=False`.
            huggingface_hub.errors.LocalEntryNotFoundError: If the Hub is unreachable and the file is not cached.
        """
        ort = _import_onnxruntime()
        session_options = _make_session_options(ort, session_options, num_threads)
        if export and file_name != ONNX_FILE_NAME:
            # Exporting would return the float graph it exports in place of the file named.
            raise ValueError(f'pass file_name or export, not both: export exports {ONNX_FILE_NAME!r}')
        if quantize is not None:
            if quantize not in get_args(QuantizedLayers):
                raise ValueError(f"quantize must be 'output' or 'linear', not {quantize!r}")
            if file_name != ONNX_FILE_NAME:
                raise ValueError(
                    f'pass file_name or quantize, not both: quantize={quantize!r} runs {_quantized_file(quantize)!r}'
                )
            file_name = _quantized_file(quantize)

        def open_session(path: Path) -> Any:
            return ort.InferenceSession(
                str(path), session_options, providers=[provider], provider_options=[provider_options or {}]
            )

        onnx_file = None if export else _find_onnx_file(model_name_or_path, file_name, revision, token)
        if onnx_file is not None:
            config = _check_export_config(model_name_or_path, onnx_file, revision, token)
            session = open_session(_download(model_name_or_path, onnx_file, revision, token))
            # Exporting model.onnx again rewrites export_config.json but leaves a quantized file as it was.
            metadata = session.get_modelmeta().custom_metadata_map
            quantized_from = metadata.get(QUANTIZED_FROM_KEY)
            # export_config.json describes the float graph that was exported last; a quantized file left beside it
            # keeps the format of the graph it was made from.
            quantized_format = metadata.get(QUANTIZED_FORMAT_KEY, '1')
            if quantized_from is not None and quantized_format != str(ONNX_FORMAT):
                raise ValueError(
                    f'{onnx_file!r} in {model_name_or_path!r} was quantized from a graph of format '
                    f'{quantized_format}, not {ONNX_FORMAT}; quantize it again with '
                    'export_dynamic_quantized_onnx_model'
                )
            if quantized_from is not None and quantized_from != config.get('weights_sha256'):
                config_file = str(PurePosixPath(onnx_file).parent / EXPORT_CONFIG_NAME)
                raise ValueError(
                    f'{onnx_file!r} in {model_name_or_path!r} was quantized from other weights than {config_file!r} '
                    f'records (SHA-256 {quantized_from}, recorded {config.get("weights_sha256")}); quantize it again '
                    'with export_dynamic_quantized_onnx_model'
                )
            return cls(session)
        if not export and quantize is None and file_name != ONNX_FILE_NAME:
            # Exporting would return the float model in place of the file asked for, such as a quantized one.
            raise FileNotFoundError(
                f'No {file_name!r} found in {model_name_or_path!r}; write it with export_dynamic_quantized_onnx_model '
                'for a quantized file, or check file_name'
            )
        if quantize is None:
            verb, done, doing = 'export', 'exported', 'Exporting the model to ONNX'
            call = f'export_onnx_model({model_name_or_path!r}'
        else:
            verb, done, doing = 'quantize', 'quantized', 'Quantizing the model to int8'
            call = f'export_dynamic_quantized_onnx_model({model_name_or_path!r}, layers={quantize!r}'
        if not export:
            logger.warning(f'No {file_name!r} found in {model_name_or_path!r}. {doing}.')
        with tempfile.TemporaryDirectory() as directory:
            if quantize is None:
                model = _load_for_export(model_name_or_path, revision=revision, token=token)
                path = _export(model, Path(directory), None)
            else:
                # Imported here: staticlms.backend.quantize imports this module.
                from staticlms.backend.quantize import _quantize_model

                path = _quantize_model(model_name_or_path, Path(directory), quantize, revision, token, export)
            session = open_session(path)
        save = (
            f'`{call})`'
            if Path(model_name_or_path).is_dir()
            else f'`{call}, push_to_hub=True, create_pr=True)` and merging the pull request'
        )
        logger.warning(
            f'Saving the {done} ONNX model is heavily recommended to avoid having to {verb} it again. '
            f'Do so with {save}.'
        )
        return cls(session)

    def logits(
        self, input_ids: np.ndarray, position_ids: np.ndarray, attention_mask: np.ndarray | None = None
    ) -> np.ndarray:
        """Score the token after the last of `input_ids`, given the tokens seen since the last `reset`.

        Args:
            input_ids (`np.ndarray`):
                `(B, T)` int64 token ids.
            position_ids (`np.ndarray`):
                `(B, T)` int64 positions, per row.
            attention_mask (`np.ndarray`, *optional*):
                `(B, T)`, 1 for a token and 0 for padding, so that the rows of a batch may hold histories of
                different lengths: a padded position takes a place in the cache, but no position of its row attends
                to it, and its scores are meaningless. `None` makes every position a token.

        Returns:
            `np.ndarray`: `(B, V)` float32 scores.

        Raises:
            ValueError: If `input_ids` is not a non-empty 2D array, `position_ids` has a different shape, the batch
                size changes without `reset()`, or `attention_mask` pads a position and the model has short
                convolutions, which read every position of a row.
        """
        input_ids = np.asarray(input_ids, dtype=np.int64)
        position_ids = np.asarray(position_ids, dtype=np.int64)
        if input_ids.ndim != 2 or input_ids.shape[0] == 0 or input_ids.shape[1] == 0:
            raise ValueError(f'input_ids must be a non-empty (batch, length) array, got shape {input_ids.shape}')
        if position_ids.shape != input_ids.shape:
            raise ValueError(f'position_ids shape {position_ids.shape} must match input_ids shape {input_ids.shape}')
        batch, length = input_ids.shape
        if attention_mask is None:
            keep = np.ones((batch, length), dtype=bool)
        else:
            mask = np.asarray(attention_mask)
            if mask.shape != input_ids.shape:
                raise ValueError(f'attention_mask shape {mask.shape} must match input_ids shape {input_ids.shape}')
            keep = mask == 1
        if any(self._conv) and not keep.all():
            raise ValueError(
                'attention_mask pads a position, but the model has short convolutions, which read every position of '
                'a row; score rows of different lengths one at a time'
            )
        # A position also attends to itself, so that a padded one has a score that is not minus infinity: an
        # all-masked row would make the softmax NaN, and NaN keys and values would spoil the cache.
        allowed = keep[:, None, :] & np.tri(length, dtype=bool) | np.eye(length, dtype=bool)
        new_bias = np.where(allowed, np.float32(0), np.float32(-np.inf))
        out = self._run(input_ids, position_ids, new_bias, np.full((batch, 1), length - 1, dtype=np.int64))
        self._write(out[1:], length, keep)
        return out[0][:, 0] if self.scores_chosen else out[0]

    def score(
        self,
        input_ids: np.ndarray,
        position_ids: np.ndarray,
        *,
        positions: np.ndarray | None = None,
        new_bias: np.ndarray | None = None,
        commit: int | None = None,
    ) -> np.ndarray:
        """Score selected positions among `input_ids` and commit only the first `commit` new tokens to the cache.

        Supports multi-token speculative verification (keeping only accepted draft tokens) and block masked-token
        denoising (`commit=0` with a custom `new_bias`).

        Args:
            input_ids (`np.ndarray`):
                `(B, T)` int64 token IDs.
            position_ids (`np.ndarray`):
                `(B, T)` int64 per-row position indices.
            positions (`np.ndarray`, *optional*):
                `(B, K)` int64 indices within the new tokens (`0` to `T - 1`) to score. Defaults to the last position.
            new_bias (`np.ndarray`, *optional*):
                `(B, T, T)` float32 attention bias among the new tokens (`0.0` to attend, `-inf` to mask; defaults to
                causal). Every new token attends to all previously committed tokens, and short-convolution layers read
                preceding tokens regardless of `new_bias`. Kept tokens (`:commit`) must not attend to discarded tokens
                (`commit:`).
            commit (`int`, *optional*):
                Number of leading new tokens (`0` to `T`) to retain in the cache; defaults to `T`.

        Returns:
            `np.ndarray`: `(B, K, V)` float32 next-token logits.

        Raises:
            ValueError: If `input_ids` is not a non-empty 2D array or `position_ids` has a different shape; if `commit`
                or `positions` is out of range; if `new_bias` lets a kept token attend to an uncommitted token; or if
                the graph was exported with `scores='last'` and `positions` selects non-final positions or `commit`
                partially commits tokens on a model with short convolutions.
        """
        input_ids = np.asarray(input_ids, dtype=np.int64)
        position_ids = np.asarray(position_ids, dtype=np.int64)
        if input_ids.ndim != 2 or input_ids.shape[0] == 0 or input_ids.shape[1] == 0:
            raise ValueError(f'input_ids must be a non-empty (batch, length) array, got shape {input_ids.shape}')
        if position_ids.shape != input_ids.shape:
            raise ValueError(f'position_ids shape {position_ids.shape} must match input_ids shape {input_ids.shape}')
        batch, length = input_ids.shape
        if commit is None:
            commit_count = length
        elif isinstance(commit, bool) or not isinstance(commit, (int, np.integer)):
            raise ValueError(f'commit must be an integer, got {commit!r}')
        else:
            commit_count = int(commit)
        if not 0 <= commit_count <= length:
            raise ValueError(f'commit must be 0 to {length}, the new positions, not {commit_count}')
        if positions is None:
            positions = np.full((batch, 1), length - 1, dtype=np.int64)
        else:
            positions = np.asarray(positions, dtype=np.int64)
        if positions.ndim != 2 or positions.shape[0] != batch or positions.shape[1] == 0:
            raise ValueError(f'positions must be a non-empty ({batch}, K) array, got shape {positions.shape}')
        if not ((0 <= positions) & (positions < length)).all():
            raise ValueError(f'positions must be 0 to {length - 1}, indices among the new positions')
        if not self.scores_chosen:
            again = "export it again with export_onnx_model(..., scores='chosen')"
            if positions.shape[1] != 1 or (positions != length - 1).any():
                raise ValueError(f'the graph scores the last position only; to score others, {again}')
            if any(self._conv) and commit_count not in (0, length):
                raise ValueError(
                    "the graph returns the short convolutions' state after the last position only, so it keeps all "
                    f'of the new positions or none; to keep {commit_count} of {length}, {again}'
                )
        if new_bias is None:
            new_bias = np.where(np.tri(length, dtype=bool), np.float32(0), np.float32(-np.inf))
            new_bias = np.broadcast_to(new_bias, (batch, length, length))
        else:
            new_bias = np.asarray(new_bias, dtype=np.float32)
            if new_bias.shape != (batch, length, length):
                raise ValueError(f'new_bias must have shape {(batch, length, length)}, got shape {new_bias.shape}')
            if not np.isneginf(new_bias[:, :commit_count, commit_count:]).all():
                # Their keys, values and convolution states would carry the positions that are thrown away.
                raise ValueError(
                    f'a kept position (the first {commit_count}) attends to a new position that is not kept'
                )
        out = self._run(input_ids, position_ids, new_bias, positions)
        self._write(out[1:], commit_count, np.ones((batch, length), dtype=bool))
        return out[0] if self.scores_chosen else out[0][:, None]

    def _run(
        self, input_ids: np.ndarray, position_ids: np.ndarray, new_bias: np.ndarray, positions: np.ndarray
    ) -> list[np.ndarray]:
        """One run of the graph over the new positions, after the kept ones; `positions` is read by a graph that
        scores chosen positions."""
        if self._past is None:
            batch = input_ids.shape[0]
            self._past = [np.zeros((batch, *shape), dtype=np.float32) for shape in self._past_shapes]
            self._bias = np.zeros((batch, 0), dtype=np.float32)
        elif input_ids.shape[0] != self._bias.shape[0]:
            raise ValueError(
                f'batch size {input_ids.shape[0]} differs from cached batch size {self._bias.shape[0]}; call reset() '
                'before changing batch size'
            )
        feed = {'input_ids': input_ids, 'position_ids': position_ids, 'past_bias': self._bias, 'new_bias': new_bias}
        if self.scores_chosen:
            feed['score_positions'] = positions
        return cast(
            list[np.ndarray], self.session.run(None, feed | dict(zip(self._past_names, self._past, strict=True)))
        )

    def _write(self, states: list[np.ndarray], count: int, keep: np.ndarray) -> None:
        """Keep the first `count` new positions of a run's `states`: their keys and values, and each short
        convolution's state after them; `keep` `(B, T)` is false at padding, which no later position attends to."""
        if count == 0:
            return
        start, capacity = self._length, self._bias.shape[1]
        end = start + count
        if end > capacity:
            # Grown by whole chunks, so that the buffers are copied once per chunk rather than at every step.
            grow = -(-end // _CACHE_CHUNK) * _CACHE_CHUNK - capacity
            self._past = [
                p if conv else np.pad(p, ((0, 0), (0, 0), (0, grow), (0, 0)))
                for p, conv in zip(cast(list[np.ndarray], self._past), self._conv, strict=True)
            ]
            self._bias = np.pad(self._bias, ((0, 0), (0, grow)), constant_values=-np.inf)
        past = cast(list[np.ndarray], self._past)
        for i, rows in enumerate(states):
            if not self._conv[i]:
                past[i][:, :, start:end] = rows[:, :, :count]
            elif self.scores_chosen:
                # The whole window: the state after `count` new positions is the kernel - 1 inputs that end there.
                past[i] = rows[:, :, count : count + self._past_shapes[i][-1]]
            else:
                past[i] = rows
        self._bias[:, start:end] = np.where(keep[:, :count], np.float32(0), np.float32(-np.inf))
        self._length = end

    def reset(self) -> None:
        self._past = None
        self._length = 0


class DecodeBatch:
    """Rows of several generations decoded one token at a time in one ONNX Runtime call, each row over its own
    history: rows join with the cache of their prompt (`add`) and leave (`remove`) between steps.

    Each row keeps its history in the first `lengths[row]` positions of the cache buffers and writes the next token's
    keys and values at its own length; `past_bias` hides the positions past it. A row so sees the positions it would
    see alone, and its scores differ from those of the row decoded alone only by rounding. With a quantized graph
    they may differ more: ONNX Runtime's dynamic quantization scales the activations of the whole batch.

    Args:
        backend: The loaded backend, whose session runs the steps. Never run itself.
    """

    def __init__(self, backend: OnnxBackend) -> None:
        self.backend = backend
        self._past: list[np.ndarray] = [np.zeros((0, *shape), dtype=np.float32) for shape in backend._past_shapes]
        self._bias = np.zeros((0, 0), dtype=np.float32)
        self.lengths = np.zeros(0, dtype=np.int64)

    def __len__(self) -> int:
        return len(self.lengths)

    def add(self, prefilled: OnnxBackend) -> None:
        """Append the rows of `prefilled`, a copy of the backend that has scored their prompts and nothing else (its
        rows all hold `prefilled._length` positions, none padded)."""
        assert prefilled._past is not None, 'score the prompts on the copy first'
        capacity = max(self._bias.shape[1], prefilled._bias.shape[1])
        # Built whole before any is assigned, so that an error (out of memory) leaves the batch as it was.
        past = [
            np.concatenate([_widened(mine, capacity, conv), _widened(theirs, capacity, conv)])
            for mine, theirs, conv in zip(self._past, prefilled._past, self.backend._conv, strict=True)
        ]
        bias = np.concatenate([_widened(self._bias, capacity), _widened(prefilled._bias, capacity)])
        lengths = np.concatenate([self.lengths, np.full(len(prefilled._bias), prefilled._length)])
        self._past, self._bias, self.lengths = past, bias, lengths

    def remove(self, rows: np.ndarray) -> None:
        """Drop the rows at the indices `rows`; the others keep their order. The buffers shrink to the whole chunks
        the longest remaining row needs, so that one long request does not widen every later step."""
        keep = np.setdiff1d(np.arange(len(self)), rows)
        lengths = self.lengths[keep]
        capacity = -(-int(lengths.max(initial=0)) // _CACHE_CHUNK) * _CACHE_CHUNK
        self._past = [p[keep] if conv else p[keep, :, :capacity] for p, conv in zip(self._past, self.backend._conv)]
        self._bias, self.lengths = self._bias[keep, :capacity], lengths

    def step(self, tokens: np.ndarray) -> np.ndarray:
        """Feed one token per row, at the position after its history, and return the `(rows, V)` float32 scores of
        the token after it."""
        rows = np.arange(len(self))
        feed = {
            'input_ids': tokens[:, None].astype(np.int64),
            'position_ids': self.lengths[:, None],
            'past_bias': self._bias,
            'new_bias': np.zeros((len(self), 1, 1), dtype=np.float32),
        }
        if self.backend.scores_chosen:
            feed['score_positions'] = np.zeros((len(self), 1), dtype=np.int64)
        out = self.backend.session.run(None, feed | dict(zip(self.backend._past_names, self._past, strict=True)))
        if self.lengths.max() >= self._bias.shape[1]:
            capacity = self._bias.shape[1] + _CACHE_CHUNK
            self._past = [_widened(p, capacity, conv) for p, conv in zip(self._past, self.backend._conv, strict=True)]
            self._bias = _widened(self._bias, capacity)
        for i, new in enumerate(out[1:]):
            if not self.backend._conv[i]:
                self._past[i][rows, :, self.lengths] = new[:, :, 0]
            elif self.backend.scores_chosen:
                # The whole window: the state after the new position is the kernel - 1 inputs that end there.
                self._past[i] = np.ascontiguousarray(new[:, :, 1:])
            else:
                self._past[i] = new
        self._bias[rows, self.lengths] = 0
        self.lengths += 1
        return out[0][:, 0] if self.backend.scores_chosen else out[0]


def _widened(array: np.ndarray, capacity: int, conv: bool = False) -> np.ndarray:
    """`array`, a cache buffer `(B, heads, C, head size)` or a bias `(B, C)`, padded to `capacity` positions: zeros in
    a buffer, minus infinity in a bias. A short convolution's state has no positions and is returned as it is."""
    if conv:
        return array
    axis = 1 if array.ndim == 2 else 2
    grow = capacity - array.shape[axis]
    if grow == 0:
        return array
    width = [(0, 0)] * array.ndim
    width[axis] = (0, grow)
    return np.pad(array, width, constant_values=-np.inf if array.ndim == 2 else 0)
