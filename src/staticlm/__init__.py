from importlib.metadata import version

from transformers import AutoConfig, AutoModel, AutoModelForCausalLM, AutoModelForMaskedLM

from staticlm.models.static_lm import (
    StaticLMConfig,
    StaticLMForCausalLM,
    StaticLMForMaskedLM,
    StaticLMModel,
    StaticLMPreTrainedModel,
)
from staticlm.static_table import load_static_table

__version__ = version('staticlm')

AutoConfig.register(StaticLMConfig.model_type, StaticLMConfig)
AutoModel.register(StaticLMConfig, StaticLMModel)
AutoModelForCausalLM.register(StaticLMConfig, StaticLMForCausalLM)
AutoModelForMaskedLM.register(StaticLMConfig, StaticLMForMaskedLM)

__all__ = [
    'StaticLMConfig',
    'StaticLMForCausalLM',
    'StaticLMForMaskedLM',
    'StaticLMModel',
    'StaticLMPreTrainedModel',
    '__version__',
    'load_static_table',
]
