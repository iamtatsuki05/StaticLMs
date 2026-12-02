"""Research models. They read a static table like `StaticLMForCausalLM` but keep their own blocks and are not part of
staticlm. Importing this package registers them with the Auto classes; `import staticlm` does not."""

from transformers import AutoConfig, AutoModel, AutoModelForCausalLM

from staticlm_research.backbones import Backbone
from staticlm_research.rescan import CONDITIONINGS, Conditioning, ReScanConfig, ReScanDecoder, ReScanOutput
from staticlm_research.span_lm import PlanSource, PlanTarget, SpanLM, SpanLMConfig, SpanLMOutput

for _config, _model in ((ReScanConfig, ReScanDecoder), (SpanLMConfig, SpanLM)):
    AutoConfig.register(_config.model_type, _config)
    AutoModel.register(_config, _model)
    AutoModelForCausalLM.register(_config, _model)

__all__ = [
    'CONDITIONINGS',
    'Backbone',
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
