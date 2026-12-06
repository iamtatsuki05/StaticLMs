"""The `onnx` backend for the RWKV-7 body (`mixer_body`): four exported graphs over one shared weight file, run by
`RecurrentOnnxBackend`, which carries the recurrent state between calls as numpy arrays.

The graphs, under `onnx/`: `step.onnx` reads one token and scores the next; `body_step.onnx` reads one token without
the output layer, for the prompt tokens whose scores nobody reads; `chunk_64.onnx` and `chunk_16.onnx` read 64 and 16
tokens per call in the chunked form of the recurrence and score the token after the last. A prompt is read by the
longest chunks first, the rest one token at a time through `body_step`, and its last token through `step`. The
graphs hold the same weights under different names, so their initializers are written once each, by content, to
`weights.bin`; `export_config.json` records the SHA-256 of every file, and the backend refuses a file that differs.
"""

import hashlib
import json
import logging
import shutil
import tempfile
from importlib.metadata import version
from pathlib import Path
from typing import Any, Literal, Self, cast

import numpy as np
import torch
from torch import nn

from staticlm.backend.onnx import (
    _INSTALL,
    _MAX_ONNX_BYTES,
    _STEP_TOLERANCE,
    EXPORT_CONFIG_NAME,
    ONNX_DIR,
    ONNX_OPSET,
    QuantizedLayers,
    _check_export_config,
    _download,
    _import_onnxruntime,
    _intra_op_threads,
    _optional_file,
    _weights_sha256,
)
from staticlm.backend.quantize import _quantize
from staticlm.models.mixer_body.modeling_mixer_body import CHUNK, RWKV7, MixerBody, MixerLayer, Shared
from staticlm.models.static_lm import StaticLMForCausalLM
from staticlm.static_table import file_sha256

logger = logging.getLogger(__name__)

RECURRENT_FORMAT = 'recurrent-1'
"""The `format` that `export_config.json` records for the graphs of this module, beside the Transformers'
`ONNX_FORMAT`."""
CHUNK_LENGTHS = (64, 16)
"""Tokens per call of the chunk graphs, longest first: the lengths the CPU speed of the RWKV-7 models was measured
with."""
GRAPHS = ('step', 'body_step', *(f'chunk_{n}' for n in CHUNK_LENGTHS))
# ONNX Runtime infers shapes before it reads external data, so a small initializer that a shape depends on (the axes
# of an Unsqueeze) must stay in the graph; those below this size do.
_INLINE_BYTES = 1024
# Every initializer in the weight file starts on a page, so that ONNX Runtime can map it rather than copy it.
_ALIGNMENT = 4096
_CHECK_PROMPTS = (3, 16, 19, 64, 80, 83)
"""Prompt lengths of the check after export, so that each graph scores a last token at any position limit: two
single tokens and the step; a chunk of 16; 16, two single tokens and the step; a chunk of 64; 64 and 16; 64, 16, two
single tokens and the step."""
_CHECK_STEPS = 4


def _files(quantize: QuantizedLayers | None) -> dict[str, str]:
    """The file of each graph and of the weights (`'weights'`), in float32 or with the int8 output layer."""
    suffix = '' if quantize is None else f'_qint8_{quantize}'
    return {graph: f'{graph}{suffix}.onnx' for graph in GRAPHS} | {'weights': f'weights{suffix}.bin'}


def is_recurrent(config: Any) -> bool:
    """Whether a `StaticLMConfig`'s body runs on `RecurrentOnnxBackend`."""
    return bool(config.get_text_config().model_type == MixerBody.config_class.model_type)


def saved_is_recurrent(model_name_or_path: str, revision: str | None, token: str | bool | None) -> bool:
    """Whether the saved model's `config.json`, local or on the Hub, names the body `is_recurrent` names; read as
    JSON, so that a Hub model is asked for that one file."""
    path = _optional_file(model_name_or_path, 'config.json', revision, token)
    if path is None:
        return False
    text_config = json.loads(path.read_text()).get('text_config') or {}
    return bool(text_config.get('model_type') == MixerBody.config_class.model_type)


def _refusal(model: StaticLMForCausalLM) -> str | None:
    body = model.model.text_model
    if not isinstance(body, MixerBody):
        return f'the recurrent export writes a mixer_body, not {type(body).__name__}'
    mixers = body.config.mixers or []
    if any(not isinstance(layer.mixer, RWKV7) for layer in cast(list[MixerLayer], list(body.layers))):
        return f'the recurrent export writes rwkv7 mixers only, not {mixers}'
    return None


def dplr_chunks(
    state: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    log_w: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """`dplr_chunked_from` for a length that is a multiple of `CHUNK`, with the unit lower-triangular system inverted
    as (I + L)(I + L^2)(I + L^4)... (L is strictly lower triangular, so L^CHUNK = 0): ONNX has no triangular solve,
    and this form needs products alone."""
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


class _Graph(nn.Module):
    """One exported graph: `forward(input_ids (B, tokens), *states)`, the states in `MixerStep`'s order. With
    `scored`, it returns the scores of the token after the last `(B, V)` and the states after the tokens; without, the
    states and the last position's output of the last layer `(B, H)`, returned so that the export keeps the last
    layer's channel mix, whose output no state reads (a Transformer's prompt call runs every layer at every position
    too, and leaves out only the output layer)."""

    def __init__(self, model: StaticLMForCausalLM, tokens: int, scored: bool) -> None:
        super().__init__()
        self.model, self.tokens, self.scored = model, tokens, scored
        self.body = cast(MixerBody, model.model.text_model)
        self.layers = cast(list[MixerLayer], list(self.body.layers))
        x = torch.zeros(1, self.body.config.hidden_size)
        self.counts = [len(layer.initial_state(x)) for layer in self.layers]

    def forward(self, input_ids: torch.Tensor, *states: torch.Tensor) -> tuple[torch.Tensor, ...]:
        stem = self.model.model
        x = stem.input_embedding(input_ids, stem.input_table)
        # One token stays (B, H) through the layers, as `MixerStep` steps it: a position axis taken off and put back
        # at every layer is two more nodes per layer in the graph that runs once per generated token.
        if self.tokens == 1:
            x = x[:, 0]
        shared: Shared = {}
        new: list[torch.Tensor] = []
        start = 0
        for layer, count in zip(self.layers, self.counts, strict=True):
            state = tuple(states[start : start + count])
            start += count
            x, state = layer.step(x, state, shared) if self.tokens == 1 else layer.scan(x, state, shared, dplr_chunks)
            new += state
        if not self.scored:
            return (*new, x if self.tokens == 1 else x[:, -1])
        scored = self.body.norm(x)[:, None] if self.tokens == 1 else self.body.norm(x[:, -1:])
        return (self.model.lm_head(scored, self.model.output_table)[:, 0], *new)


def _initial_states(model: StaticLMForCausalLM, batch: int) -> list[torch.Tensor]:
    body = cast(MixerBody, model.model.text_model)
    x = next(body.parameters()).new_zeros(batch, body.config.hidden_size)
    return [s for layer in cast(list[MixerLayer], list(body.layers)) for s in layer.initial_state(x)]


def export_graph(model: StaticLMForCausalLM, graph: str, path: Path) -> None:
    """Export `graph` (a name of `GRAPHS`) of `model` to `path`, its weights inside the file."""
    tokens = int(graph.removeprefix('chunk_')) if graph.startswith('chunk_') else 1
    module = _Graph(model, tokens, scored=graph != 'body_step').eval()
    states = _initial_states(model, 2)
    names = [f'state.{i}' for i in range(len(states))]
    news = [f'new.{i}' for i in range(len(states))]
    batch = torch.export.Dim('batch')
    with torch.no_grad():
        program = torch.onnx.export(
            module,
            (torch.zeros(2, tokens, dtype=torch.long), *states),
            dynamo=True,
            opset_version=ONNX_OPSET,
            input_names=['input_ids', *names],
            output_names=['logits', *news] if module.scored else [*news, 'hidden'],
            dynamic_shapes=({0: batch}, tuple({0: batch} for _ in states)),
            external_data=False,
            verbose=False,
        )
    assert program is not None
    program.save(str(path))


def _write_set(graphs: dict[str, Path], directory: Path, quantize: QuantizedLayers | None) -> None:
    """Write the graphs at `graphs` (by name, weights inside each file) to `directory` under their names of `_files`,
    every initializer of `_INLINE_BYTES` or more moved to one weight file, once per content, on `_ALIGNMENT`."""
    import onnx

    files = _files(quantize)
    offsets: dict[str, tuple[int, int]] = {}
    directory.mkdir(parents=True, exist_ok=True)
    with open(directory / files['weights'], 'wb') as weights:
        for graph, source in graphs.items():
            model = onnx.load(str(source))
            for tensor in model.graph.initializer:
                data = onnx.numpy_helper.to_array(tensor).tobytes()
                if len(data) < _INLINE_BYTES:
                    continue
                key = hashlib.sha256(data).hexdigest()
                if key not in offsets:
                    weights.write(b'\0' * (-weights.tell() % _ALIGNMENT))
                    offsets[key] = (weights.tell(), len(data))
                    weights.write(data)
                offset, length = offsets[key]
                for field in ('float_data', 'int32_data', 'int64_data', 'double_data', 'uint64_data'):
                    tensor.ClearField(field)
                # set_external_data takes a tensor that holds its data as raw bytes, and leaves them in it.
                tensor.raw_data = data
                onnx.external_data_helper.set_external_data(tensor, files['weights'], offset, length)
                tensor.ClearField('raw_data')
                tensor.data_location = onnx.TensorProto.EXTERNAL
            onnx.save(model, str(directory / files[graph]))


class RecurrentOnnxBackend:
    """The RWKV-7 model exported to ONNX (`export_onnx_model`), run in ONNX Runtime sessions of its four graphs; it
    carries the recurrent state as numpy arrays. `position_ids` are not read: the state carries the order.

    Args:
        sessions: An `onnxruntime.InferenceSession` of each graph of `GRAPHS`, by name.
    """

    def __init__(self, sessions: dict[str, Any]) -> None:
        self.sessions = sessions
        inputs = sessions['step'].get_inputs()
        self._names = [i.name for i in inputs[1:]]
        self._shapes = [tuple(i.shape[1:]) for i in inputs[1:]]
        for graph, session in sessions.items():
            names = [i.name for i in session.get_inputs()]
            outputs = [o.name for o in session.get_outputs()]
            news = [f'new.{i}' for i in range(len(self._names))]
            expected = [*news, 'hidden'] if graph == 'body_step' else ['logits', *news]
            if names != ['input_ids', *self._names] or outputs != expected:
                raise ValueError(
                    f'the {graph} graph has the inputs {names} and the outputs {outputs}, not those of a graph that '
                    'export_onnx_model writes for a mixer_body'
                )
        self._chunks = [(n, sessions[f'chunk_{n}']) for n in CHUNK_LENGTHS]
        self._states: list[np.ndarray] | None = None
        # Kept while the backend lives: a set made in memory, whose weight file the sessions may map.
        self._scratch: tempfile.TemporaryDirectory[str] | None = None

    @classmethod
    def from_pretrained(
        cls,
        model_name_or_path: str,
        *,
        revision: str | None = None,
        token: str | bool | None = None,
        quantize: Literal['output'] | None = None,
        provider: str = 'CPUExecutionProvider',
        provider_options: dict[str, Any] | None = None,
        session_options: Any = None,
        export: bool = False,
        num_threads: int | None = None,
    ) -> Self:
        """Open the exported graphs, exporting them first when the files have none.

        Args:
            model_name_or_path (`str`):
                A local directory or a Hugging Face Hub repository id.
            revision (`str`, *optional*):
                The Hub revision.
            token (`str` or `bool`, *optional*):
                The Hub token.
            quantize (`Literal['output']`, *optional*):
                Run the graphs with the output layer in int8, which `export_dynamic_quantized_onnx_model(...,
                layers='output')` writes. When they are missing, they are made the same way in a temporary directory
                with a warning that says how to save them. `None` runs the float32 graphs.
            provider (`str`, *optional*, defaults to `'CPUExecutionProvider'`):
                The ONNX Runtime execution provider.
            provider_options (`dict[str, Any]`, *optional*):
                The options of `provider`.
            session_options (`onnxruntime.SessionOptions`, *optional*):
                The options the sessions are opened with, as given, in place of `num_threads` and its default.
            export (`bool`, *optional*, defaults to `False`):
                Export from the PyTorch weights in a temporary directory even if the files exist. Without it, missing
                files are made with a warning.
            num_threads (`int`, *optional*):
                ONNX Runtime's `intra_op_num_threads`. `None` uses the smaller of 4 and the CPUs this process may
                use; `0` uses ONNX Runtime's default.

        Raises:
            ImportError: onnxruntime is not installed, or, to export, onnx or onnxscript.
            ValueError: `num_threads` is negative, or given with `session_options`; `quantize` is not `'output'`.
            ValueError: The files were not written by `export_onnx_model` for this model: `export_config.json` names
                another graph format or opset, or records other weights than the model's `model.safetensors`, or a
                file whose SHA-256 differs from the one it records.
            ValueError: The model is exported here, and the export refuses it or its check against PyTorch fails.
        """
        ort = _import_onnxruntime()
        if session_options is not None and num_threads is not None:
            raise ValueError(
                'pass num_threads or session_options, not both: set intra_op_num_threads on the session options'
            )
        if quantize not in (None, 'output'):
            raise ValueError(
                f"quantize must be 'output' (the int8 output layer) or None for a mixer_body, not {quantize!r}"
            )
        if session_options is None:
            session_options = ort.SessionOptions()
            session_options.intra_op_num_threads = _intra_op_threads(num_threads)

        def open_set(directory: Path) -> dict[str, Any]:
            return {
                graph: ort.InferenceSession(
                    str(directory / file),
                    session_options,
                    providers=[provider],
                    provider_options=[provider_options or {}],
                )
                for graph, file in _files(quantize).items()
                if graph != 'weights'
            }

        saved = None if export else _saved_set(model_name_or_path, quantize, revision, token)
        if saved is not None:
            return cls(open_set(saved))
        scratch = tempfile.TemporaryDirectory()
        onnx_dir = Path(scratch.name) / ONNX_DIR
        floats = None if export or quantize is None else _saved_set(model_name_or_path, None, revision, token)
        if floats is not None:
            onnx_dir.mkdir()
            for file in (*_files(None).values(), EXPORT_CONFIG_NAME):
                shutil.copy(floats / file, onnx_dir / file)
        else:
            if not export:
                logger.warning(f'No ONNX export found in {model_name_or_path!r}. Exporting the model to ONNX.')
            model = StaticLMForCausalLM.from_pretrained(model_name_or_path, revision=revision, token=token)
            export_recurrent(model, Path(scratch.name), _weights_sha256(model_name_or_path, revision, token))
        if quantize is not None:
            if floats is not None and not export:
                logger.warning(f'No int8 graphs found in {model_name_or_path!r}. Quantizing the exported graphs.')
            quantize_recurrent(onnx_dir, quantize)
        backend = cls(open_set(onnx_dir))
        backend._scratch = scratch
        if quantize is not None:
            call = f'export_dynamic_quantized_onnx_model({model_name_or_path!r}, layers={quantize!r}'
        else:
            call = f'export_onnx_model({model_name_or_path!r}'
        save = f'`{call})`' if Path(model_name_or_path).is_dir() else f'`{call}, push_to_hub=True, create_pr=True)`'
        logger.warning(f'Saving the ONNX graphs is heavily recommended to avoid making them again. Do so with {save}.')
        return backend

    def logits(self, input_ids: np.ndarray, position_ids: np.ndarray) -> np.ndarray:
        """Score the token after the last of `input_ids` `(B, T)`, given the tokens read since the last `reset`: the
        longest chunks first, then one token at a time."""
        ids = np.asarray(input_ids, dtype=np.int64)
        if self._states is None:
            self._states = [np.zeros((len(ids), *shape), dtype=np.float32) for shape in self._shapes]
        scores: np.ndarray | None = None
        start, length = 0, ids.shape[1]
        for size, session in self._chunks:
            while length - start >= size:
                scores = self._run(session, ids[:, start : start + size])
                start += size
        for t in range(start, length - 1):
            self._run(self.sessions['body_step'], ids[:, t : t + 1])
        if start < length:
            scores = self._run(self.sessions['step'], ids[:, length - 1 :])
        return cast(np.ndarray, scores)

    def _run(self, session: Any, ids: np.ndarray) -> np.ndarray:
        out = session.run(None, {'input_ids': ids} | dict(zip(self._names, cast(list[np.ndarray], self._states))))
        if session is self.sessions['body_step']:
            self._states, last = out[:-1], out[-1]
            return cast(np.ndarray, last)
        self._states = out[1:]
        return cast(np.ndarray, out[0])

    def reset(self) -> None:
        self._states = None


def _saved_set(
    model_name_or_path: str, quantize: QuantizedLayers | None, revision: str | None, token: str | bool | None
) -> Path | None:
    """The directory of the model's saved graphs of `quantize`, each file checked against the SHA-256 that
    `export_config.json` records; `None` when there is no export, or no such set in it.

    Raises:
        ValueError: The export is of another format or opset, or of other weights, or a file differs.
    """
    config_file = f'{ONNX_DIR}/{EXPORT_CONFIG_NAME}'
    if _optional_file(model_name_or_path, config_file, revision, token) is None:
        return None
    config = _check_export_config(model_name_or_path, config_file, revision, token, RECURRENT_FORMAT)
    recorded = config.get('sha256', {})
    files = _files(quantize)
    if not set(files.values()) <= set(recorded):
        return None
    directory = None
    for file in files.values():
        path = _download(model_name_or_path, f'{ONNX_DIR}/{file}', revision, token)
        if file_sha256(path) != recorded[file]:
            raise ValueError(
                f'{ONNX_DIR}/{file} in {model_name_or_path!r} differs from the file export_onnx_model wrote (SHA-256 '
                f'{recorded[file]}); export it again with export_onnx_model'
                + ('' if quantize is None else ' and export_dynamic_quantized_onnx_model')
            )
        directory = path.parent
    return directory


def export_recurrent(model: StaticLMForCausalLM, directory: Path, weights_sha256: str | None) -> None:
    """Write the float32 graphs of `model` and `export_config.json` to `directory / 'onnx'`, after checking that they
    score as `model` does; files of an earlier export there are replaced, and an int8 set is dropped from the record.

    Raises:
        ValueError: The body is not of rwkv7 mixers, or the graphs score otherwise than `model`.
        ImportError: onnx, onnxscript or onnxruntime is not installed.
    """
    for module in ('onnx', 'onnxscript', 'onnxruntime'):
        try:
            __import__(module)
        except ImportError as e:
            raise ImportError(f'exporting to ONNX needs {module}: {_INSTALL}') from e
    refusal = _refusal(model)
    if refusal is not None:
        raise ValueError(f'{refusal}; run this model with the torch backend')
    size = sum(t.numel() * t.element_size() for t in (*model.parameters(), *model.buffers()))
    if size >= _MAX_ONNX_BYTES:
        raise ValueError(
            f'the model has {size} bytes of weights, more than an ONNX graph holds before they are moved out'
        )
    model = model.float().eval()
    with tempfile.TemporaryDirectory() as scratch:
        inline = {graph: Path(scratch) / f'{graph}.inline.onnx' for graph in GRAPHS}
        for graph, path in inline.items():
            export_graph(model, graph, path)
        staged = Path(scratch) / ONNX_DIR
        _write_set(inline, staged, None)
        _check(model, staged)
        onnx_dir = directory / ONNX_DIR
        onnx_dir.mkdir(parents=True, exist_ok=True)
        files = list(_files(None).values())
        for file in files:
            shutil.move(staged / file, onnx_dir / file)
    export_config = {
        'format': RECURRENT_FORMAT,
        'opset': ONNX_OPSET,
        'torch': torch.__version__,
        'onnx': version('onnx'),
        'onnxscript': version('onnxscript'),
        'onnxruntime': version('onnxruntime'),
        'chunk_lengths': list(CHUNK_LENGTHS),
        'weights_sha256': weights_sha256,
        'sha256': {file: file_sha256(onnx_dir / file) for file in files},
    }
    (onnx_dir / EXPORT_CONFIG_NAME).write_text(json.dumps(export_config, indent=2) + '\n')


def quantize_recurrent(onnx_dir: Path, layers: QuantizedLayers) -> None:
    """Write the graphs with the output layer in int8 beside the float32 ones in `onnx_dir`, sharing their own weight
    file, and record their SHA-256 in `export_config.json`.

    Raises:
        ValueError: `layers` is not `'output'`; the float32 graphs differ from the record; or the quantizer made
            other matrices int8 than the output layer's.
    """
    if layers != 'output':
        raise ValueError(f"a mixer_body is quantized with layers='output' only, not {layers!r}")
    config_path = onnx_dir / EXPORT_CONFIG_NAME
    config = json.loads(config_path.read_text())
    floats = _files(None)
    for file in floats.values():
        if file_sha256(onnx_dir / file) != config['sha256'].get(file):
            raise ValueError(f'{onnx_dir / file} differs from the file export_onnx_model wrote; export it again')
    with tempfile.TemporaryDirectory() as scratch:
        import onnx

        made: dict[str, Path] = {}
        for graph in GRAPHS:
            inline = Path(scratch) / f'{graph}.float.onnx'
            onnx.save(onnx.load(str(onnx_dir / floats[graph])), str(inline))
            if graph == 'body_step':
                # No output layer: the float graph, in this set so that the set maps one weight file.
                made[graph] = inline
            else:
                made[graph] = Path(scratch) / f'{graph}.int8.onnx'
                _quantize(inline, made[graph], layers, config.get('weights_sha256'))
        _write_set(made, Path(scratch) / ONNX_DIR, layers)
        quantized = list(_files(layers).values())
        for file in quantized:
            shutil.move(Path(scratch) / ONNX_DIR / file, onnx_dir / file)
    config['sha256'] |= {file: file_sha256(onnx_dir / file) for file in quantized}
    config_path.write_text(json.dumps(config, indent=2) + '\n')


def _check(model: StaticLMForCausalLM, directory: Path) -> None:
    """Refuse the float32 graphs in `directory` unless they score as `model`'s forward over the whole sequence: a
    batch of 2 random prompts of each length of `_CHECK_PROMPTS` within the position limit (so that every graph a
    prompt can reach scores a last token), the longest followed by up to `_CHECK_STEPS` tokens one at a time.

    Raises:
        ValueError: A score differs by more than `_STEP_TOLERANCE` times the largest magnitude of a score (at least
            1).
    """
    ort = _import_onnxruntime()
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    files = _files(None)
    backend = RecurrentOnnxBackend(
        {
            g: ort.InferenceSession(str(directory / files[g]), options, providers=['CPUExecutionProvider'])
            for g in GRAPHS
        }
    )
    limit = cast(int, model.config.get_text_config().max_position_embeddings)
    prompts = [p for p in _CHECK_PROMPTS if p <= limit] or [limit]
    length = min(prompts[-1] + _CHECK_STEPS, limit)
    ids = torch.randint(0, model.config.vocab_size, (2, length), generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        expected = model(ids).logits.numpy()
    unread = np.empty((2, 0), dtype=np.int64)
    got, want = [], []
    for prompt in prompts:
        backend.reset()
        got.append(backend.logits(ids[:, :prompt].numpy(), unread))
        want.append(expected[:, prompt - 1])
    for t in range(prompts[-1], length):
        got.append(backend.logits(ids[:, t : t + 1].numpy(), unread))
        want.append(expected[:, t])
    worst = max(float(np.abs(g - w).max()) for g, w in zip(got, want, strict=True))
    largest = max(1.0, *(float(np.abs(w).max()) for w in want))
    # Written so that a NaN difference fails too.
    if not worst <= _STEP_TOLERANCE * largest:
        raise ValueError(
            f'the exported graphs score otherwise than the model, by up to {worst:.3g} (largest score '
            f'{largest:.3g}); run this model with the torch backend'
        )


def write_quantized(model_name_or_path: str, directory: Path, layers: QuantizedLayers) -> None:
    """Write the int8 set of the saved model to `directory / 'onnx'` beside its float32 set: the saved one (copied
    there from the Hub), or one exported there first when the model has none.

    Raises:
        ValueError: `layers` is not `'output'`, or as `export_recurrent` and `quantize_recurrent`.
    """
    if layers != 'output':
        raise ValueError(f"a mixer_body is quantized with layers='output' only, not {layers!r}")
    onnx_dir = directory / ONNX_DIR
    floats = _saved_set(model_name_or_path, None, None, None)
    if floats is None:
        model = StaticLMForCausalLM.from_pretrained(model_name_or_path)
        export_recurrent(model, directory, _weights_sha256(model_name_or_path, None, None))
    elif floats.resolve() != onnx_dir.resolve():
        onnx_dir.mkdir(parents=True, exist_ok=True)
        for file in (*_files(None).values(), EXPORT_CONFIG_NAME):
            shutil.copy(floats / file, onnx_dir / file)
    quantize_recurrent(onnx_dir, layers)
