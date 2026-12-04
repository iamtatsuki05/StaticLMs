"""The small Transformer the tests build, stated here so that they do not depend on the library's default one."""

from typing import Any

from staticlm import StaticLMConfig

SMALL_GPT2: dict[str, Any] = {
    'model_type': 'gpt2',
    'n_embd': 256,
    'n_layer': 1,
    'n_head': 4,
    'n_positions': 512,
    'activation_function': 'gelu',
    'resid_pdrop': 0.0,
    'embd_pdrop': 0.0,
    'attn_pdrop': 0.0,
    'summary_first_dropout': 0.0,
    'vocab_size': 1,
    'bos_token_id': None,
    'eos_token_id': None,
}
"""A `text_config`: one pre-LayerNorm GPT-2 layer of width 256 with 4 heads and exact GELU, without dropout, over 512
positions; tests change its width, depth and positions."""


def small_gpt2_overrides(**fields: Any) -> str:
    """`SMALL_GPT2 | fields` as `text_config_overrides` of `staticlm train`, on top of the default GPT-2."""
    # A string override cannot set None, so the BOS and EOS ids are left to the default, which must have none.
    default = StaticLMConfig().get_text_config()
    assert default.bos_token_id is None and default.eos_token_id is None
    stated = {name: value for name, value in (SMALL_GPT2 | fields).items() if value is not None}
    del stated['model_type']
    return ','.join(f'{name}={value}' for name, value in stated.items())
