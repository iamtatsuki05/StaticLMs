from importlib.metadata import version

from transformers import AutoConfig, AutoModel

from staticlm.model import (
    Backbone,
    Conditioning,
    InputEmbedding,
    OutputEmbedding,
    PlanSource,
    PlanTarget,
    ReScanConfig,
    ReScanDecoder,
    ReScanOutput,
    SpanLM,
    SpanLMConfig,
    SpanLMOutput,
    StaticLM,
    StaticLMConfig,
    StaticLMOutput,
    TableSource,
    load_static_table,
)

__version__ = version('staticlm')

for _config, _model in ((ReScanConfig, ReScanDecoder), (StaticLMConfig, StaticLM), (SpanLMConfig, SpanLM)):
    AutoConfig.register(_config.model_type, _config)
    AutoModel.register(_config, _model)

__all__ = [
    'Backbone',
    'Conditioning',
    'InputEmbedding',
    'OutputEmbedding',
    'PlanSource',
    'PlanTarget',
    'ReScanConfig',
    'ReScanDecoder',
    'ReScanOutput',
    'SpanLM',
    'SpanLMConfig',
    'SpanLMOutput',
    'StaticLM',
    'StaticLMConfig',
    'StaticLMOutput',
    'TableSource',
    '__version__',
    'load_static_table',
]
