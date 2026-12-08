"""Research models. They read a static table like `StaticLMForCausalLM` but keep their own blocks and are not part of
staticlms. Importing this package registers them with the Auto classes; `import staticlms` does not."""

from transformers import AutoConfig, AutoModel, AutoModelForCausalLM, PreTrainedConfig, PreTrainedModel

# Adds the research mixers (conv, mlstm, delta, hymba) to staticlms' mixer_body, beside its rwkv7.
import staticlms_research.mixer_body  # noqa: F401
from staticlms_research.backbones import Backbone
from staticlms_research.front_conv import LlamaFrontConvConfig, LlamaFrontConvModel
from staticlms_research.loop_body import LlamaLoopConfig, LlamaLoopModel
from staticlms_research.position_bodies import POSITION_BODIES
from staticlms_research.recurrent_body import RecurrentBody, RecurrentBodyConfig
from staticlms_research.rescan import CONDITIONINGS, Conditioning, ReScanConfig, ReScanDecoder, ReScanOutput
from staticlms_research.span_lm import PlanSource, PlanTarget, SpanLM, SpanLMConfig, SpanLMOutput

for _config, _model in ((ReScanConfig, ReScanDecoder), (SpanLMConfig, SpanLM)):
    AutoConfig.register(_config.model_type, _config)
    AutoModel.register(_config, _model)
    AutoModelForCausalLM.register(_config, _model)
# Bodies for StaticLMForCausalLM's text_config, not language models of their own.
_bodies: list[tuple[type[PreTrainedConfig], type[PreTrainedModel]]] = [
    *POSITION_BODIES,
    (RecurrentBodyConfig, RecurrentBody),
    (LlamaFrontConvConfig, LlamaFrontConvModel),
    (LlamaLoopConfig, LlamaLoopModel),
]
for _body_config, _body in _bodies:
    AutoConfig.register(_body_config.model_type, _body_config)
    AutoModel.register(_body_config, _body)

__all__ = [
    'CONDITIONINGS',
    'Backbone',
    'Conditioning',
    'PlanSource',
    'PlanTarget',
    'ReScanConfig',
    'ReScanDecoder',
    'ReScanOutput',
    'RecurrentBody',
    'RecurrentBodyConfig',
    'SpanLM',
    'SpanLMConfig',
    'SpanLMOutput',
]
