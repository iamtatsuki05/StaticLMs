from importlib.metadata import version

from transformers import AutoConfig, AutoModel, AutoModelForCausalLM

from staticlm import experimental  # noqa: F401  # registers the research models with AutoConfig / AutoModel
from staticlm.models.backbones import Backbone
from staticlm.models.input_embeddings import InputEmbedding
from staticlm.models.output_embeddings import OutputEmbedding
from staticlm.models.static_lm import StaticLMConfig, StaticLMForCausalLM, StaticLMModel, StaticLMPreTrainedModel
from staticlm.models.static_table import TableSource, load_static_table

__version__ = version('staticlm')

AutoConfig.register(StaticLMConfig.model_type, StaticLMConfig)
# AutoModel gives the language model, not the headless `StaticLMModel`: evaluation loads every architecture
# through AutoModel and needs its logits.
AutoModel.register(StaticLMConfig, StaticLMForCausalLM)
AutoModelForCausalLM.register(StaticLMConfig, StaticLMForCausalLM)

__all__ = [
    'Backbone',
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
