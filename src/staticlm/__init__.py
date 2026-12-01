from importlib.metadata import version

from transformers import AutoConfig, AutoModel, AutoModelForCausalLM

from staticlm import experimental  # noqa: F401  # registers the research models with the Auto classes
from staticlm.models.input_embeddings import InputEmbedding
from staticlm.models.output_embeddings import OutputEmbedding
from staticlm.models.static_lm import StaticLMConfig, StaticLMForCausalLM, StaticLMModel, StaticLMPreTrainedModel
from staticlm.models.static_table import TableSource, load_static_table

__version__ = version('staticlm')

AutoConfig.register(StaticLMConfig.model_type, StaticLMConfig)
AutoModel.register(StaticLMConfig, StaticLMModel)
AutoModelForCausalLM.register(StaticLMConfig, StaticLMForCausalLM)

__all__ = [
    'InputEmbedding',
    'OutputEmbedding',
    'StaticLMConfig',
    'StaticLMForCausalLM',
    'StaticLMModel',
    'StaticLMPreTrainedModel',
    'TableSource',
    '__version__',
    'load_static_table',
]
