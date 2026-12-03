"""The position variants of `staticlm_research.position_bodies` (from the prototype of draft PR #80, for the lfm2 and
Llama bodies of the grid)."""

from typing import Any

import pytest
import torch

from staticlm import StaticLMConfig, StaticLMForCausalLM
from staticlm_research.position_bodies import Lfm2NoRopeModel, Lfm2SinusoidalModel, LlamaNoRopeModel

V, D, H = 13, 4, 8
LLAMA: dict[str, Any] = {
    'hidden_size': H,
    'num_hidden_layers': 2,
    'num_attention_heads': 2,
    'num_key_value_heads': 2,
    'intermediate_size': 16,
    'max_position_embeddings': 32,
    'attention_dropout': 0.0,
    'vocab_size': 1,
}
LFM2: dict[str, Any] = LLAMA | {
    'layer_types': ['conv', 'full_attention'],
    'conv_L_cache': 3,
    'block_auto_adjust_ff_dim': False,
    'bos_token_id': None,
    'eos_token_id': None,
    'pad_token_id': None,
}
LFM2.pop('attention_dropout')
BODIES: dict[str, tuple[dict[str, Any], type | None]] = {
    'llama': ({'model_type': 'llama', **LLAMA}, None),
    'llama_norope': ({'model_type': 'llama_norope', **LLAMA}, LlamaNoRopeModel),
    'lfm2': ({'model_type': 'lfm2', **LFM2}, None),
    'lfm2_norope': ({'model_type': 'lfm2_norope', **LFM2}, Lfm2NoRopeModel),
    'lfm2_sinusoidal': ({'model_type': 'lfm2_sinusoidal', **LFM2}, Lfm2SinusoidalModel),
}
VARIANTS = ('llama_norope', 'lfm2_norope', 'lfm2_sinusoidal')


def _model(name: str) -> StaticLMForCausalLM:
    torch.manual_seed(0)
    config = StaticLMConfig(
        vocab_size=V, embedding_size=D, input_embedding='static_small', text_config=BODIES[name][0]
    )
    return StaticLMForCausalLM(config, torch.randn(V, D)).eval()


@pytest.mark.parametrize('name', VARIANTS)
def test_text_config_builds_the_variant_with_the_parameters_and_weights_of_its_base_body(name: str) -> None:
    model = _model(name)
    assert type(model.model.text_model) is BODIES[name][1]
    # Same seed, same draws: nothing is added or left out but the position information, which has no parameter.
    base = _model(name.split('_')[0]).model.text_model.state_dict()
    body = model.model.text_model
    assert isinstance(body, torch.nn.Module)
    variant = {key: value for key, value in body.state_dict().items() if key != 'positions.table'}
    assert variant.keys() == base.keys() - {'rotary_emb.inv_freq', 'rotary_emb.original_inv_freq'}
    for key, value in variant.items():
        torch.testing.assert_close(value, base[key], rtol=0, atol=0, msg=key)


@pytest.mark.parametrize(
    ('name', 'positional'),
    [('llama', True), ('lfm2', True), ('lfm2_sinusoidal', True), ('llama_norope', False), ('lfm2_norope', False)],
)
def test_logits_depend_on_the_positions_only_with_position_information(name: str, positional: bool) -> None:
    model = _model(name)
    x = torch.randint(0, V, (1, 10))
    # Stretched, not shifted: RoPE sees only the distances between positions. The convolutions read no positions.
    stretched = torch.arange(10)[None] * 2
    with torch.no_grad():
        a, b = model(x).logits, model(x, position_ids=stretched).logits
    assert torch.allclose(a, b, atol=1e-6) is not positional


def test_sinusoids_are_those_of_the_formula() -> None:
    table = _model('lfm2_sinusoidal').model.text_model.positions.table
    position, i = 7, 2
    angle = torch.tensor(position / 10000 ** (2 * i / H))
    torch.testing.assert_close(table[position, 2 * i : 2 * i + 2], torch.stack((angle.sin(), angle.cos())))


def test_a_sinusoidal_body_generates_from_a_cache_at_the_positions_it_was_scored_at() -> None:
    model = _model('lfm2_sinusoidal')
    x = torch.randint(0, V, (1, 6))
    with torch.no_grad():
        whole = model(x).logits[:, -1]
        prefix = model(x[:, :-1], use_cache=True)
        step = model(x[:, -1:], cache=prefix.cache, use_cache=True).logits[:, -1]
    torch.testing.assert_close(step, whole, rtol=1e-5, atol=1e-5)
