from pathlib import Path
from typing import Any

import pytest
import torch
from transformers import AutoModelForCausalLM

from staticlm import StaticLMConfig, StaticLMForCausalLM
from staticlm_research.position_bodies import GPT2NoPosModel, GPT2SinusoidalModel, LlamaNoRopeModel

V, D, H = 13, 4, 8
GPT2: dict[str, Any] = {
    'n_embd': H,
    'n_layer': 2,
    'n_head': 2,
    'n_positions': 32,
    'resid_pdrop': 0.0,
    'embd_pdrop': 0.0,
    'attn_pdrop': 0.0,
    'summary_first_dropout': 0.0,
    'vocab_size': 1,
}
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
BODIES = {
    'gpt2': ({'model_type': 'gpt2', **GPT2}, None),
    'gpt2_nopos': ({'model_type': 'gpt2_nopos', **GPT2}, GPT2NoPosModel),
    'gpt2_sinusoidal': ({'model_type': 'gpt2_sinusoidal', **GPT2}, GPT2SinusoidalModel),
    'llama': ({'model_type': 'llama', **LLAMA}, None),
    'llama_norope': ({'model_type': 'llama_norope', **LLAMA}, LlamaNoRopeModel),
}
VARIANTS = ('gpt2_nopos', 'gpt2_sinusoidal', 'llama_norope')


def _model(name: str) -> StaticLMForCausalLM:
    torch.manual_seed(0)
    config = StaticLMConfig(
        vocab_size=V,
        embedding_size=D,
        input_embedding='static_small',
        output_embedding='learned',
        text_config=BODIES[name][0],
    )
    return StaticLMForCausalLM(config, torch.randn(V, D)).eval()


@pytest.mark.parametrize('name', VARIANTS)
def test_text_config_builds_the_variant_and_it_survives_saving(tmp_path: Path, name: str) -> None:
    model = _model(name)
    assert type(model.model.text_model) is BODIES[name][1]
    model.save_pretrained(tmp_path)
    loaded = AutoModelForCausalLM.from_pretrained(tmp_path).eval()
    x = torch.randint(0, V, (2, 20))
    torch.testing.assert_close(loaded(x).logits, model(x).logits, rtol=0, atol=0)


@pytest.mark.parametrize('name', VARIANTS)
def test_the_variant_trains_no_position_parameter(name: str) -> None:
    trained = {n for n, p in _model(name).model.text_model.named_parameters() if p.requires_grad}
    # Everything else matches the body it comes from: only the position table is gone (GPT-2) or never was (Llama).
    base = {n for n, _ in _model(name.split('_')[0]).model.text_model.named_parameters()}
    assert trained == base - {'wpe.weight'}


@pytest.mark.parametrize('name', VARIANTS)
def test_the_variant_starts_from_the_weights_of_its_base_body(name: str) -> None:
    # Same seed, same draws: GPT-2's scaled c_proj initialization included.
    base = _model(name.split('_')[0]).model.text_model.state_dict()
    for key, value in _model(name).model.text_model.state_dict().items():
        if key in base:
            torch.testing.assert_close(value, base[key], rtol=0, atol=0, msg=key)


@pytest.mark.parametrize(
    ('name', 'positional'),
    [('gpt2', True), ('gpt2_sinusoidal', True), ('llama', True), ('gpt2_nopos', False), ('llama_norope', False)],
)
def test_logits_depend_on_the_positions_only_with_position_information(name: str, positional: bool) -> None:
    model = _model(name)
    x = torch.randint(0, V, (1, 10))
    # Stretched, not shifted: RoPE sees only the distances between positions.
    stretched = torch.arange(10)[None] * 2
    with torch.no_grad():
        a, b = model(x).logits, model(x, position_ids=stretched).logits
    assert torch.allclose(a, b, atol=1e-6) is not positional


def test_sinusoids_are_those_of_the_formula() -> None:
    table = _model('gpt2_sinusoidal').model.text_model.wpe.table
    position, i = 7, 2
    angle = torch.tensor(position / 10000 ** (2 * i / H))
    torch.testing.assert_close(table[position, 2 * i : 2 * i + 2], torch.stack((angle.sin(), angle.cos())))
