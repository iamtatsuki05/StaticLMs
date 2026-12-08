"""`attn_implementation` in a training config reaches the model's Transformer."""

from typing import Any

import pytest
from transformers.utils import is_flash_attn_2_available

from staticlms import StaticLMForCausalLM
from staticlms.cli.train import build_trainer
from tests.cli.conftest import Parse


@pytest.mark.parametrize(('given', 'runs'), [('eager', 'eager'), ('sdpa', 'staticlms_sdpa')])
def test_the_config_sets_the_attention(train_config: dict[str, Any], parse: Parse, given: str, runs: str) -> None:
    model = build_trainer(parse(train_config | {'attn_implementation': given})).model

    assert isinstance(model, StaticLMForCausalLM)
    assert model.model.text_model.config._attn_implementation == runs


@pytest.mark.skipif(is_flash_attn_2_available(), reason='flash-attn is installed with a CUDA GPU')
def test_flash_attention_2_in_the_config_fails_without_the_package(train_config: dict[str, Any], parse: Parse) -> None:
    with pytest.raises(ImportError, match='flash-attn package'):
        build_trainer(parse(train_config | {'attn_implementation': 'flash_attention_2'}))


def test_an_unknown_attention_in_the_config_is_refused(train_config: dict[str, Any], parse: Parse) -> None:
    with pytest.raises((ValueError, SystemExit)):
        parse(train_config | {'attn_implementation': 'flex_attention'})
