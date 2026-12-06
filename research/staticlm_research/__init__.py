"""Research models. They read a static table like `StaticLMForCausalLM` but keep their own blocks and are not part of
staticlm. Importing this package registers them with the Auto classes; `import staticlm` does not."""

from transformers import AutoConfig, AutoModel, AutoModelForCausalLM, PreTrainedConfig, PreTrainedModel

# Adds the research mixers (conv, mlstm, delta, hymba) to staticlm's mixer_body, beside its rwkv7.
import staticlm_research.mixer_body  # noqa: F401
from staticlm_research.backbones import Backbone
from staticlm_research.front_conv import LlamaFrontConvConfig, LlamaFrontConvModel
from staticlm_research.loop_body import LlamaLoopConfig, LlamaLoopModel
from staticlm_research.position_bodies import POSITION_BODIES
from staticlm_research.recurrent_body import RecurrentBody, RecurrentBodyConfig
from staticlm_research.rescan import CONDITIONINGS, Conditioning, ReScanConfig, ReScanDecoder, ReScanOutput
from staticlm_research.span_lm import PlanSource, PlanTarget, SpanLM, SpanLMConfig, SpanLMOutput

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
