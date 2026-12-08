"""Inference backends and ONNX Runtime backend family dispatch (`OnnxFamily`, `onnx_family`, `onnx_export_refusal`)."""

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from huggingface_hub.errors import StrictDataclassClassValidationError
from transformers import AutoConfig

from staticlms.backend.onnx import (
    OnnxBackend,
    QuantizedLayers,
    ScoredPositions,
    _export,
    _optional_file,
    transformer_onnx_refusal,
    usable_cpus,
)
from staticlms.backend.quantize import _quantize_model
from staticlms.backend.recurrent_onnx import (
    RecurrentOnnxBackend,
    export_recurrent,
    recurrent_onnx_refusal,
    write_quantized,
)
from staticlms.models.mixer_body.modeling_mixer_body import MixerBody
from staticlms.models.static_lm import StaticLMForCausalLM


@dataclass(frozen=True)
class OnnxFamily:
    """Capabilities and entry points of an ONNX Runtime backend family keyed by backbone `model_type`."""

    backend_cls: type[Any]
    refusal: Callable[[Any], str | None]
    export: Callable[[StaticLMForCausalLM, Path, str | None, ScoredPositions], None]
    quantize: Callable[[str, Path, QuantizedLayers], None]
    supports_continuous_batching: bool = False
    supports_file_name: bool = False


def _export_transformer(
    model: StaticLMForCausalLM, directory: Path, weights_sha256: str | None, scores: ScoredPositions
) -> None:
    _export(model, directory, weights_sha256, scores)


def _quantize_transformer(model_name_or_path: str, directory: Path, layers: QuantizedLayers) -> None:
    _quantize_model(model_name_or_path, directory, layers, None, None, export=False)


def _export_recurrent(
    model: StaticLMForCausalLM, directory: Path, weights_sha256: str | None, scores: ScoredPositions
) -> None:
    if scores != 'last':
        raise ValueError(f"a mixer_body is exported with scores='last' only, not {scores!r}")
    export_recurrent(model, directory, weights_sha256)


TRANSFORMER_ONNX_FAMILY = OnnxFamily(
    backend_cls=OnnxBackend,
    refusal=transformer_onnx_refusal,
    export=_export_transformer,
    quantize=_quantize_transformer,
    supports_continuous_batching=True,
    supports_file_name=True,
)

RECURRENT_ONNX_FAMILY = OnnxFamily(
    backend_cls=RecurrentOnnxBackend,
    refusal=recurrent_onnx_refusal,
    export=_export_recurrent,
    quantize=write_quantized,
    supports_continuous_batching=False,
    supports_file_name=False,
)

ONNX_FAMILIES: dict[str, OnnxFamily] = {
    MixerBody.config_class.model_type: RECURRENT_ONNX_FAMILY,
}


def _text_config(config_or_text_config: Any) -> Any:
    if isinstance(config_or_text_config, dict):
        sub = config_or_text_config.get('text_config')
        return sub if isinstance(sub, dict) else config_or_text_config
    if hasattr(config_or_text_config, 'get_text_config'):
        return config_or_text_config.get_text_config()
    return config_or_text_config


def onnx_family(config_or_text_config: Any) -> OnnxFamily:
    """Return the `OnnxFamily` handling `config_or_text_config` (`StaticLMConfig`, `text_config`, or JSON `dict`)."""
    text_config = _text_config(config_or_text_config)
    model_type = (
        text_config.get('model_type') if isinstance(text_config, dict) else getattr(text_config, 'model_type', None)
    )
    return ONNX_FAMILIES.get(cast(str, model_type or ''), TRANSFORMER_ONNX_FAMILY)


def saved_onnx_family(
    model_name_or_path: str, revision: str | None = None, token: str | bool | None = None
) -> OnnxFamily:
    """Return the `OnnxFamily` for a saved checkpoint directory or Hub repository without downloading weights."""
    path = _optional_file(model_name_or_path, 'config.json', revision, token)
    return onnx_family({} if path is None else json.loads(path.read_text()))


def onnx_export_refusal(config_or_text_config: Any) -> str | None:
    """Return why `export_onnx_model` refuses `config_or_text_config`, or `None` when ONNX export is supported."""
    text_config = _text_config(config_or_text_config)
    if isinstance(text_config, dict):
        model_type = text_config.get('model_type')
        if isinstance(model_type, str):
            try:
                text_config = AutoConfig.for_model(
                    model_type, **{k: v for k, v in text_config.items() if k != 'model_type'}
                )
            except (KeyError, TypeError, ValueError, StrictDataclassClassValidationError):
                pass
    return onnx_family(text_config).refusal(text_config)


__all__ = [
    'ONNX_FAMILIES',
    'RECURRENT_ONNX_FAMILY',
    'TRANSFORMER_ONNX_FAMILY',
    'OnnxFamily',
    'onnx_export_refusal',
    'onnx_family',
    'saved_onnx_family',
    'usable_cpus',
]
