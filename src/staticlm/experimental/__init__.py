"""Research models. They are built on the same static table as `StaticLMForCausalLM` but are not part of the main API."""

from transformers import AutoConfig, AutoModel

from staticlm.experimental.rescan import CONDITIONINGS, Conditioning, ReScanConfig, ReScanDecoder, ReScanOutput
from staticlm.experimental.span_lm import PlanSource, PlanTarget, SpanLM, SpanLMConfig, SpanLMOutput

for _config, _model in ((ReScanConfig, ReScanDecoder), (SpanLMConfig, SpanLM)):
    AutoConfig.register(_config.model_type, _config)
    AutoModel.register(_config, _model)

__all__ = [
    'CONDITIONINGS',
    'Conditioning',
    'PlanSource',
    'PlanTarget',
    'ReScanConfig',
    'ReScanDecoder',
    'ReScanOutput',
    'SpanLM',
    'SpanLMConfig',
    'SpanLMOutput',
]
