"""Behaviour every staticlm model shares: a static table that stays frozen through saving, loading and training."""

from collections.abc import Callable
from pathlib import Path

import pytest
import torch
from transformers import AutoModelForCausalLM

from staticlm import StaticLMConfig, StaticLMForCausalLM
from staticlm.experimental import ReScanConfig, ReScanDecoder, SpanLM, SpanLMConfig
from staticlm.models.static_lm.configuration_static_lm import DEFAULT_TEXT_CONFIG

V, D = 11, 4

Model = ReScanDecoder | SpanLM | StaticLMForCausalLM

MODELS: dict[str, Callable[[], Model]] = {
    'rescan': lambda: ReScanDecoder(ReScanConfig(vocab_size=V, embedding_size=D, hidden_size=8), torch.randn(V, D)),
    'static_lm': lambda: StaticLMForCausalLM(
        StaticLMConfig(
            vocab_size=V,
            embedding_size=D,
            input_embedding='static',
            text_config=DEFAULT_TEXT_CONFIG | {'n_embd': 8, 'n_positions': 16},
        ),
        torch.randn(V, D),
    ),
    'span_lm': lambda: SpanLM(
        SpanLMConfig(vocab_size=V, embedding_size=D, hidden_size=8, max_position_embeddings=16, span_length=4),
        torch.randn(V, D),
    ),
}


def _loaders(path: Path, model_class: type[Model]) -> list[Model]:
    with_info, _ = model_class.from_pretrained(path, output_loading_info=True)
    return [model_class.from_pretrained(path), AutoModelForCausalLM.from_pretrained(path), with_info]


@pytest.mark.parametrize('name', sorted(MODELS))
def test_loaded_static_table_stays_frozen(tmp_path: Path, name: str) -> None:
    model = MODELS[name]()
    model.save_pretrained(tmp_path)

    for loaded in _loaders(tmp_path, type(model)):
        # A trainable table would be fine-tuned along with the rest of the model.
        assert isinstance(loaded.static_table, torch.nn.Parameter)
        assert not loaded.static_table.requires_grad
        assert torch.equal(loaded.static_table, model.static_table)
        assert all(p is not loaded.static_table for p in loaded.parameters() if p.requires_grad)


@pytest.mark.parametrize('name', sorted(MODELS))
def test_training_a_loaded_model_leaves_the_table_unchanged(tmp_path: Path, name: str) -> None:
    MODELS[name]().save_pretrained(tmp_path)
    model = AutoModelForCausalLM.from_pretrained(tmp_path).train()
    table = model.static_table.detach().clone()
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=0.1, weight_decay=0.1)
    x = torch.randint(0, V, (2, 16 if name == 'span_lm' else 8))
    loss = model(x, labels=x).loss
    loss.backward()
    optimizer.step()
    assert torch.equal(model.static_table, table)
