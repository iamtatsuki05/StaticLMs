"""The shipped language model configs (`examples/config/model/*.json` of `static_lm`) must build a model without
dropout.

The `mlm_*` configs describe a bidirectional Transformer and build the masked language model.
"""

import json
from pathlib import Path

import pytest
import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForMaskedLM

from staticlms import StaticLMConfig, StaticLMForCausalLM, StaticLMForMaskedLM

CONFIG_DIR = Path(__file__).parents[2] / 'examples' / 'config' / 'model'
LM_CONFIGS = [p for p in sorted(CONFIG_DIR.glob('*.json')) if json.loads(p.read_text())['model_type'] == 'static_lm']


@pytest.mark.parametrize('path', LM_CONFIGS, ids=lambda p: p.name)
def test_model_config_builds_a_model(path: Path) -> None:
    config = AutoConfig.from_pretrained(path)
    assert isinstance(config, StaticLMConfig)

    masked = path.name.startswith('mlm_')
    auto_class = AutoModelForMaskedLM if masked else AutoModelForCausalLM

    model = auto_class.from_config(config, static_table=torch.randn(config.vocab_size, config.embedding_size))

    assert isinstance(model, StaticLMForMaskedLM if masked else StaticLMForCausalLM)
    x = torch.randint(0, config.vocab_size, (1, 8))
    model.train()
    # Dropout would make two training-mode passes differ.
    torch.testing.assert_close(model(x).logits, model(x).logits, rtol=0, atol=0)
