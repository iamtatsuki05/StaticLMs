"""The shipped model configs (`config/model/*.json`) must build a model without dropout."""

from pathlib import Path

import pytest
import torch
from transformers import AutoConfig, AutoModelForCausalLM

from staticlm import StaticLMConfig, StaticLMForCausalLM

CONFIG_DIR = Path(__file__).parents[3] / 'config' / 'model'


@pytest.mark.parametrize('path', sorted(CONFIG_DIR.glob('*.json')), ids=lambda p: p.name)
def test_model_config_builds_a_model(path: Path) -> None:
    config = AutoConfig.from_pretrained(path)
    assert isinstance(config, StaticLMConfig)

    model = AutoModelForCausalLM.from_config(
        config, static_table=torch.randn(config.vocab_size, config.embedding_size)
    )

    assert isinstance(model, StaticLMForCausalLM)
    x = torch.randint(0, config.vocab_size, (1, 8))
    model.train()
    # Dropout would make two training-mode passes differ.
    torch.testing.assert_close(model(x).logits, model(x).logits, rtol=0, atol=0)
