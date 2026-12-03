"""The `onnx` generation backend: a `StaticLMForCausalLM` exported to ONNX and run in ONNX Runtime."""

import hashlib
import json
import logging
import os
import tempfile
from importlib.metadata import version
from pathlib import Path, PurePosixPath
from typing import Any, Literal, Self, get_args

import httpx2
import numpy as np
import torch
from huggingface_hub import HfApi, hf_hub_download
from huggingface_hub.errors import LocalEntryNotFoundError, OfflineModeIsEnabled, RemoteEntryNotFoundError
from transformers import DynamicCache

from staticlm.models.static_lm import StaticLMForCausalLM

logger = logging.getLogger(__name__)

ONNX_OPSET = 20
"""The opset of the exported graph: the dynamo exporter's own, which ONNX Runtime 1.20 and later run."""
ONNX_DIR = 'onnx'
ONNX_FILE_NAME = 'model.onnx'
EXPORT_CONFIG_NAME = 'export_config.json'
WEIGHTS_NAME = 'model.safetensors'
QUANTIZED_FROM_KEY = 'quantized_from_weights_sha256'
"""The metadata key of a quantized graph that records the SHA-256 of the weights it was quantized from."""
QuantizedLayers = Literal['output', 'linear']
"""The matrices `export_dynamic_quantized_onnx_model` makes int8, and the `quantize` of the `onnx` backend."""
_INSTALL = "pip install 'staticlm[onnx]'"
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


def _intra_op_threads(num_threads: int | None) -> int:
    """The `intra_op_num_threads` for `num_threads`: `None` is the smaller of 4 and the CPUs this process may use.

    ONNX Runtime's own default (0) starts a thread per physical core of the machine and pins each to a core, which is
    slow when the process may use only some of the CPUs, as in a Slurm job or a container with a CPU set.
    """
    if num_threads is None:
        usable = len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else os.cpu_count()
        return min(4, usable or 1)
    if num_threads < 0:
        raise ValueError(f'num_threads must be 0 or more, got {num_threads}')
    return num_threads


class _WithCache(torch.nn.Module):
    """The model's forward over flat tensors: the past keys and values in, the next-token scores of the last position
    and the present keys and values (past and new) out, as an exported graph takes them."""

    def __init__(self, model: StaticLMForCausalLM) -> None:
        super().__init__()
        self.model = model

    def forward(self, input_ids: torch.Tensor, position_ids: torch.Tensor, *past: torch.Tensor) -> tuple[Any, ...]:
        cache = DynamicCache(config=self.model.config)
        for layer in range(len(past) // 2):
            cache.update(past[2 * layer], past[2 * layer + 1], layer)
        out = self.model(input_ids, position_ids=position_ids, cache=cache, use_cache=True)
        present = [t for layer in out.cache.layers for t in (layer.keys, layer.values)]
        return (out.logits[:, -1], *present)


def _quantized_file(layers: QuantizedLayers) -> str:
    return f'{ONNX_DIR}/model_qint8_{layers}.onnx'


def _cache_names(prefix: str, layers: int) -> list[str]:
    return [f'{prefix}.{layer}.{kind}' for layer in range(layers) for kind in ('key', 'value')]


def _sha256(path: Path) -> str:
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def _export(model: StaticLMForCausalLM, directory: Path, weights_sha256: str | None) -> Path:
    """Write `onnx/model.onnx` and `onnx/export_config.json` of `model` under `directory`; return the model's path.

    The graph has dynamic batch, input and past lengths, so one graph takes the prompt at once and then one token at
    a time. It is exported in float32. `weights_sha256` is the SHA-256 of the `model.safetensors` it comes from.
    """
    for module in ('onnx', 'onnxscript', 'onnxruntime'):
        try:
            __import__(module)
        except ImportError as e:
            raise ImportError(f'exporting to ONNX needs {module}: {_INSTALL}') from e
    model = model.float().eval()
    size = sum(t.numel() * t.element_size() for t in (*model.parameters(), *model.buffers()))
    if size >= _MAX_ONNX_BYTES:
        raise ValueError(f'the model has {size} bytes of weights, more than an ONNX file holds without external data')
    # Example shapes of 2 and 3: torch.export fixes a dimension it sees as 0 or 1.
    with torch.no_grad():
        prefix = model(torch.zeros(2, 3, dtype=torch.long), cache=DynamicCache(config=model.config), use_cache=True)
    past = [t for layer in prefix.cache.layers for t in (layer.keys, layer.values)]
    layers = len(past) // 2
    input_names = ['input_ids', 'position_ids', *_cache_names('past', layers)]
    output_names = ['logits', *_cache_names('present', layers)]
    batch, sequence, past_length = (torch.export.Dim(name) for name in ('batch', 'sequence', 'past'))
    tokens = {0: batch, 1: sequence}
    dynamic_shapes = (tokens, tokens, tuple({0: batch, 2: past_length} for _ in past))
    example = (torch.zeros(2, 2, dtype=torch.long), torch.tensor([[3, 4], [3, 4]]), *past)
    with torch.no_grad():
        program = torch.onnx.export(
            _WithCache(model),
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
    onnx_dir.mkdir(parents=True, exist_ok=True)
    path = onnx_dir / ONNX_FILE_NAME
    program.save(str(path))
    export_config = {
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


def export_onnx_model(model_name_or_path: str, push_to_hub: bool = False, create_pr: bool = False) -> None:
    """Export a saved `StaticLMForCausalLM` to `onnx/model.onnx`, with `onnx/export_config.json`, for
    `StaticLMGenerator.from_pretrained(..., backend='onnx')`.

    Args:
        model_name_or_path (`str`):
            A directory written by `save_pretrained`, where the files are written; or, with `push_to_hub`, a Hugging
            Face Hub repository id, to which they are uploaded.
        push_to_hub (`bool`, *optional*, defaults to `False`):
            Upload `onnx/` to the Hub repository `model_name_or_path`.
        create_pr (`bool`, *optional*, defaults to `False`):
            Upload as a pull request on the Hub repository.

    Raises:
        ValueError: Without `push_to_hub`, `model_name_or_path` is not a local directory, or `create_pr` is set; or
            the model has no `model.safetensors`, or holds 2 GiB of weights or more.
        ImportError: onnx, onnxscript or onnxruntime is not installed.
    """
    if not push_to_hub:
        if create_pr:
            raise ValueError('create_pr needs push_to_hub=True')
        if not Path(model_name_or_path).is_dir():
            raise ValueError(
                f'{model_name_or_path!r} is not a local directory; to export a Hub model, pass push_to_hub=True'
            )
        weights = Path(model_name_or_path) / WEIGHTS_NAME
        if not weights.is_file():
            raise ValueError(f'{model_name_or_path!r} has no {WEIGHTS_NAME}, whose hash the export records')
        _export(StaticLMForCausalLM.from_pretrained(model_name_or_path), Path(model_name_or_path), _sha256(weights))
        return
    model = StaticLMForCausalLM.from_pretrained(model_name_or_path)
    # The file from_pretrained has just downloaded, read from the cache.
    weights_sha256 = _sha256(Path(hf_hub_download(model_name_or_path, WEIGHTS_NAME)))
    with tempfile.TemporaryDirectory() as directory:
        _export(model, Path(directory), weights_sha256)
        HfApi().upload_folder(
            repo_id=model_name_or_path,
            folder_path=Path(directory) / ONNX_DIR,
            path_in_repo=ONNX_DIR,
            commit_message='Add the model exported to ONNX',
            create_pr=create_pr,
        )


def _download(model_name_or_path: str, file_name: str, revision: str | None, token: str | bool | None) -> Path:
    if Path(model_name_or_path).is_dir():
        path = Path(model_name_or_path) / file_name
        if not path.is_file():
            raise FileNotFoundError(path)
        return path
    return Path(hf_hub_download(model_name_or_path, file_name, revision=revision, token=token))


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
            _download(model_name_or_path, candidate, revision, token)
            return candidate
        # First: LocalEntryNotFoundError is also a FileNotFoundError.
        except LocalEntryNotFoundError as e:
            unreachable = e
        except (FileNotFoundError, RemoteEntryNotFoundError):
            continue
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
    model_name_or_path: str, onnx_file: str, revision: str | None, token: str | bool | None
) -> dict[str, Any]:
    """Refuse an ONNX file whose `export_config.json` is missing, names another opset, or records other weights than
    the model's `model.safetensors`; return the config.

    Raises:
        ValueError: As above.
    """
    redo = (
        'export it again with export_onnx_model, and quantize it again with export_dynamic_quantized_onnx_model if it '
        'is a quantized file; or pass model_kwargs={"export": True} to export the float model in memory'
    )
    config_file = str(PurePosixPath(onnx_file).parent / EXPORT_CONFIG_NAME)
    try:
        config = json.loads(_download(model_name_or_path, config_file, revision, token).read_text())
    except LocalEntryNotFoundError:
        raise
    except (FileNotFoundError, RemoteEntryNotFoundError):
        raise ValueError(f'{onnx_file!r} in {model_name_or_path!r} has no {config_file!r}; {redo}') from None
    if config.get('opset') != ONNX_OPSET:
        raise ValueError(
            f'{onnx_file!r} in {model_name_or_path!r} is at opset {config.get("opset")}, not {ONNX_OPSET}; {redo}'
        )
    if Path(model_name_or_path).is_dir():
        weights = Path(model_name_or_path) / WEIGHTS_NAME
        current = _sha256(weights) if weights.is_file() else None
    else:
        current = _hub_weights_sha256(model_name_or_path, revision, token)
    if current is not None and current != config.get('weights_sha256'):
        raise ValueError(
            f'{onnx_file!r} in {model_name_or_path!r} was exported from other weights than its {WEIGHTS_NAME} '
            f'(SHA-256 {config.get("weights_sha256")}, now {current}); {redo}'
        )
    return config


class OnnxBackend:
    """The model exported to ONNX, run in an ONNX Runtime session. It keeps the keys and values as numpy arrays.

    Args:
        session: An `onnxruntime.InferenceSession` of a graph written by `export_onnx_model`.
    """

    def __init__(self, session: Any) -> None:
        self.session = session
        inputs = session.get_inputs()
        names = [i.name for i in inputs]
        outputs = [o.name for o in session.get_outputs()]
        layers = (len(names) - 2) // 2
        if names != ['input_ids', 'position_ids', *_cache_names('past', layers)] or outputs != [
            'logits',
            *_cache_names('present', layers),
        ]:
            raise ValueError(
                f'the ONNX graph has the inputs {names} and the outputs {outputs}, not those of a graph that '
                'export_onnx_model writes'
            )
        self._past_names = names[2:]
        # (heads, head size) of each past input, whose shape is (batch, heads, past, head size).
        self._past_shapes = [(i.shape[1], i.shape[3]) for i in inputs[2:]]
        self._past: list[np.ndarray] | None = None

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
        """Open the exported model, exporting it first when the files have none.

        Args:
            model_name_or_path (`str`):
                A local directory or a Hugging Face Hub repository id.
            revision (`str`, *optional*):
                The Hub revision.
            token (`str` or `bool`, *optional*):
                The Hub token.
            file_name (`str`, *optional*, defaults to `'model.onnx'`):
                The ONNX file, looked up under the root and then under `onnx/`.
            quantize (`Literal['output', 'linear']`, *optional*):
                Run `onnx/model_qint8_<quantize>.onnx`, the graph `export_dynamic_quantized_onnx_model(...,
                layers=quantize)` writes. When it is missing, the model is quantized the same way in a temporary
                directory, after exporting it if `onnx/model.onnx` is missing too, with a warning that says how to
                save the file; neither graph is written into the model's directory or the Hub cache.
            provider (`str`, *optional*, defaults to `'CPUExecutionProvider'`):
                The ONNX Runtime execution provider.
            provider_options (`dict[str, Any]`, *optional*):
                The options of `provider`, passed to ONNX Runtime with it.
            session_options (`onnxruntime.SessionOptions`, *optional*):
                The options the session is opened with, as given: staticlm does not change them, so its default
                thread count does not apply, and the session takes ONNX Runtime's own unless they set
                `intra_op_num_threads`.
            export (`bool`, *optional*, defaults to `False`):
                Export from the PyTorch weights even if the ONNX file exists, and, with `quantize`, quantize that
                export. Without it, a missing `onnx/model.onnx` is exported with a warning, a missing quantized file
                is made as `quantize` says, and any other missing `file_name` is an error.
            num_threads (`int`, *optional*):
                ONNX Runtime's `intra_op_num_threads`. `None` uses the smaller of 4 and the CPUs this process may
                use; `0` uses ONNX Runtime's default, a thread per physical core, each pinned to a core.

        Raises:
            ImportError: onnxruntime is not installed, or, to export, onnx or onnxscript.
            ValueError: `num_threads` is negative; `num_threads` and `session_options` are both given; `quantize` is
                not `'output'` or `'linear'`, or is given with a `file_name` other than `model.onnx`.
            ValueError: The ONNX file was not written by `export_onnx_model` for this model: its
                `export_config.json` is missing or names another opset, it was exported from other weights than the
                model's `model.safetensors` (checked on a Hub repository only when the Hub can be reached), or its
                inputs and outputs are not those of an exported graph; or a file written by
                `export_dynamic_quantized_onnx_model` was quantized from other weights than `export_config.json`
                records.
            FileNotFoundError: `file_name` is not `model.onnx`, `export` is not set, and the file is not found.
            huggingface_hub.errors.LocalEntryNotFoundError: The Hub cannot be reached and the ONNX file is not in
                the cache.
        """
        ort = _import_onnxruntime()
        if session_options is not None and num_threads is not None:
            raise ValueError(
                'pass num_threads or session_options, not both: set intra_op_num_threads on the session options'
            )
        if session_options is None:
            session_options = ort.SessionOptions()
            session_options.intra_op_num_threads = _intra_op_threads(num_threads)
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
            quantized_from = session.get_modelmeta().custom_metadata_map.get(QUANTIZED_FROM_KEY)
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
                model = StaticLMForCausalLM.from_pretrained(model_name_or_path, revision=revision, token=token)
                path = _export(model, Path(directory), None)
            else:
                # Imported here: staticlm.backend.quantize imports this module.
                from staticlm.backend.quantize import _quantize_model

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

    def logits(self, input_ids: np.ndarray, position_ids: np.ndarray) -> np.ndarray:
        if self._past is None:
            self._past = [np.zeros((len(input_ids), h, 0, d), dtype=np.float32) for h, d in self._past_shapes]
        out = self.session.run(
            None, {'input_ids': input_ids, 'position_ids': position_ids, **dict(zip(self._past_names, self._past))}
        )
        self._past = out[1:]
        return out[0]

    def reset(self) -> None:
        self._past = None
