"""Research models. They read a static table like `StaticLMForCausalLM` but keep their own blocks and are not part of
staticlm. Importing this package registers them with the Auto classes; `import staticlm` does not."""

from transformers import AutoConfig, AutoModel, AutoModelForCausalLM, PreTrainedConfig, PreTrainedModel

from staticlm.models.static_lm.modeling_static_lm import BODY_LAYER_KINDS
from staticlm_research.backbones import Backbone
from staticlm_research.deep_prompt import LlamaDeepPromptConfig, LlamaDeepPromptModel
from staticlm_research.front_conv import LlamaFrontConvConfig, LlamaFrontConvModel
from staticlm_research.loop_body import LlamaLoopConfig, LlamaLoopModel
from staticlm_research.mixer_body import MixerBody, MixerBodyConfig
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
    (MixerBodyConfig, MixerBody),
    (LlamaFrontConvConfig, LlamaFrontConvModel),
    (LlamaLoopConfig, LlamaLoopModel),
    (LlamaDeepPromptConfig, LlamaDeepPromptModel),
]
for _body_config, _body in _bodies:
    AutoConfig.register(_body_config.model_type, _body_config)
    AutoModel.register(_body_config, _body)
# The mixer of each layer names its kind, so that learning_rate_multipliers can address body.conv, body.delta, ...
BODY_LAYER_KINDS[MixerBodyConfig.model_type] = 'mixers'

__all__ = [
    'CONDITIONINGS',
    'Backbone',
    'Conditioning',
    'MixerBody',
    'MixerBodyConfig',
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
