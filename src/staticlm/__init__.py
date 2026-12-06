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

from staticlm.models.mixer_body import MixerBody, MixerBodyConfig
from staticlm.models.static_lm import (
    StaticLMConfig,
    StaticLMForCausalLM,
    StaticLMForMaskedLM,
    StaticLMForSequenceClassification,
    StaticLMModel,
    StaticLMPreTrainedModel,
)
from staticlm.models.static_lm.modeling_static_lm import (
    BODY_LAYER_KINDS,
    INPUT_EMBEDDINGS,
    OUTPUT_EMBEDDINGS,
    InputSpec,
    OutputSpec,
    TableUse,
)
from staticlm.static_table import load_static_table

if TYPE_CHECKING:
    from staticlm.backend.onnx import export_onnx_model
    from staticlm.backend.quantize import export_dynamic_quantized_onnx_model
    from staticlm.data_collator import PackedCausalLMCollator, PackedMaskedLMCollator
    from staticlm.evaluation import EvaluationResult, evaluate_language_model
    from staticlm.generator import GENERATION_BACKENDS, StaticLMGenerator, StaticLMTextGenerator
    from staticlm.trainer import StaticLMTrainer
    from staticlm.training_args import StaticLMTrainingArguments

__version__ = version('staticlm')
"""The installed version of `staticlm`."""

AutoConfig.register(StaticLMConfig.model_type, StaticLMConfig)
AutoModel.register(StaticLMConfig, StaticLMModel)
AutoModelForCausalLM.register(StaticLMConfig, StaticLMForCausalLM)
AutoModelForMaskedLM.register(StaticLMConfig, StaticLMForMaskedLM)
AutoModelForSequenceClassification.register(StaticLMConfig, StaticLMForSequenceClassification)
# The RWKV-7 body, a body for StaticLMForCausalLM's text_config rather than a language model of its own. The mixer of
# each layer names its kind, so that learning_rate_multipliers can address body.rwkv7.
AutoConfig.register(MixerBodyConfig.model_type, MixerBodyConfig)
AutoModel.register(MixerBodyConfig, MixerBody)
BODY_LAYER_KINDS[MixerBodyConfig.model_type] = 'mixers'

# Imported on first access, so that `import staticlm` does not load datasets, pyarrow, pydantic or the ONNX packages.
_LAZY_IMPORTS = {
    'export_dynamic_quantized_onnx_model': 'staticlm.backend.quantize',
    'export_onnx_model': 'staticlm.backend.onnx',
    'PackedCausalLMCollator': 'staticlm.data_collator',
    'PackedMaskedLMCollator': 'staticlm.data_collator',
    'EvaluationResult': 'staticlm.evaluation',
    'evaluate_language_model': 'staticlm.evaluation',
    'GENERATION_BACKENDS': 'staticlm.generator',
    'StaticLMGenerator': 'staticlm.generator',
    'StaticLMTextGenerator': 'staticlm.generator',
    'StaticLMTrainer': 'staticlm.trainer',
    'StaticLMTrainingArguments': 'staticlm.training_args',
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
