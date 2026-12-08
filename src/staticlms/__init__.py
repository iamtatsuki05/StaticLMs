import importlib
from importlib.metadata import version
from typing import TYPE_CHECKING, Any

from transformers import (
    AutoConfig,
    AutoModel,
    AutoModelForCausalLM,
    AutoModelForMaskedLM,
    AutoModelForSequenceClassification,
)

from staticlms.models.mixer_body import MixerBody, MixerBodyConfig
from staticlms.models.static_lm import (
    StaticLMConfig,
    StaticLMForCausalLM,
    StaticLMForMaskedLM,
    StaticLMForSequenceClassification,
    StaticLMModel,
    StaticLMPreTrainedModel,
)
from staticlms.models.static_lm.modeling_static_lm import (
    INPUT_EMBEDDINGS,
    OUTPUT_EMBEDDINGS,
    InputSpec,
    OutputSpec,
    TableUse,
)
from staticlms.static_table import load_static_table

if TYPE_CHECKING:
    from staticlms.backend.onnx import export_onnx_model
    from staticlms.backend.quantize import export_dynamic_quantized_onnx_model
    from staticlms.data_collator import PackedCausalLMCollator, PackedMaskedLMCollator
    from staticlms.evaluation import EvaluationResult, evaluate_language_model
    from staticlms.generator import GENERATION_BACKENDS, StaticLMGenerator, StaticLMTextGenerator
    from staticlms.trainer import StaticLMTrainer
    from staticlms.training_args import StaticLMTrainingArguments

__version__ = version('staticlms')
"""Installed version string of `staticlms`."""

AutoConfig.register(StaticLMConfig.model_type, StaticLMConfig)
AutoModel.register(StaticLMConfig, StaticLMModel)
AutoModelForCausalLM.register(StaticLMConfig, StaticLMForCausalLM)
AutoModelForMaskedLM.register(StaticLMConfig, StaticLMForMaskedLM)
AutoModelForSequenceClassification.register(StaticLMConfig, StaticLMForSequenceClassification)
AutoConfig.register(MixerBodyConfig.model_type, MixerBodyConfig)
AutoModel.register(MixerBodyConfig, MixerBody)

# Imported on first access, so that `import staticlms` does not load datasets, pyarrow, pydantic or the ONNX packages.
_LAZY_IMPORTS = {
    'export_dynamic_quantized_onnx_model': 'staticlms.backend.quantize',
    'export_onnx_model': 'staticlms.backend.onnx',
    'PackedCausalLMCollator': 'staticlms.data_collator',
    'PackedMaskedLMCollator': 'staticlms.data_collator',
    'EvaluationResult': 'staticlms.evaluation',
    'evaluate_language_model': 'staticlms.evaluation',
    'GENERATION_BACKENDS': 'staticlms.generator',
    'StaticLMGenerator': 'staticlms.generator',
    'StaticLMTextGenerator': 'staticlms.generator',
    'StaticLMTrainer': 'staticlms.trainer',
    'StaticLMTrainingArguments': 'staticlms.training_args',
}


if not TYPE_CHECKING:
    # Defined only at run time, so that type checkers see the names imported above and reject unknown ones.

    def __getattr__(name: str) -> Any:
        if name not in _LAZY_IMPORTS:
            raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
        return getattr(importlib.import_module(_LAZY_IMPORTS[name]), name)


def __dir__() -> list[str]:
    return sorted(globals().keys() | _LAZY_IMPORTS.keys())


__all__ = [
    'GENERATION_BACKENDS',
    'INPUT_EMBEDDINGS',
    'OUTPUT_EMBEDDINGS',
    'EvaluationResult',
    'InputSpec',
    'OutputSpec',
    'PackedCausalLMCollator',
    'PackedMaskedLMCollator',
    'StaticLMConfig',
    'StaticLMForCausalLM',
    'StaticLMForMaskedLM',
    'StaticLMForSequenceClassification',
    'StaticLMGenerator',
    'StaticLMModel',
    'StaticLMPreTrainedModel',
    'StaticLMTextGenerator',
    'StaticLMTrainer',
    'StaticLMTrainingArguments',
    'TableUse',
    '__version__',
    'evaluate_language_model',
    'export_dynamic_quantized_onnx_model',
    'export_onnx_model',
    'load_static_table',
]
