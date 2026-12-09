"""Behaviour of the research models that every staticlms model shares: a static table that stays frozen through saving,
loading and training."""

from collections.abc import Callable
from pathlib import Path

import pytest
import torch
from transformers import AutoModelForCausalLM

from staticlms_research import ReScanConfig, ReScanDecoder, SpanLM, SpanLMConfig

V, D = 11, 4

Model = ReScanDecoder | SpanLM
MODELS: dict[str, Callable[[], Model]] = {
    'rescan': lambda: ReScanDecoder(ReScanConfig(vocab_size=V, embedding_size=D, hidden_size=8), torch.randn(V, D)),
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


HALF_DTYPES = (torch.bfloat16, torch.float16)
HALF_DEVICES = ('cpu', 'mps') if torch.backends.mps.is_available() else ('cpu',)


@pytest.mark.parametrize('device', HALF_DEVICES)
@pytest.mark.parametrize('dtype', HALF_DTYPES)
@pytest.mark.parametrize('backbone', ['transformer', 'gru', 'lstm'])
@pytest.mark.parametrize('conditioning', ['raw', 'residual'])
def test_rescan_loads_and_runs_in_half_precision(
    tmp_path: Path, device: str, dtype: torch.dtype, backbone: str, conditioning: str
) -> None:
    config = ReScanConfig(
        vocab_size=V,
        embedding_size=D,
        hidden_size=8,
        num_hidden_layers=1,
        num_attention_heads=2,
        max_position_embeddings=8,
        backbone=backbone,
        conditioning=conditioning,
    )
    ReScanDecoder(config, torch.randn(V, D)).save_pretrained(tmp_path)
    loaded = ReScanDecoder.from_pretrained(tmp_path, dtype=dtype).to(device).eval()

    assert loaded.static_table.dtype == dtype
    ids = torch.randint(0, V, (2, 6), device=device)
    out = loaded(ids, labels=ids)
    assert out.logits is not None and out.logits.dtype == dtype
    assert out.loss is not None and bool(torch.isfinite(out.loss))

    sentence = loaded.sentence_embedding(ids)
    assert sentence.dtype == dtype
    for given in (sentence, sentence.float()):
        cond_out = loaded(ids, sentence_embedding=given, noise_std=0.1)
        assert cond_out.logits is not None and cond_out.logits.dtype == dtype
    generated = loaded.generate(sentence, 4)
    assert generated.shape == (2, 4)


@pytest.mark.parametrize('device', HALF_DEVICES)
@pytest.mark.parametrize('dtype', HALF_DTYPES)
@pytest.mark.parametrize('conditioning', ['raw', 'residual'])
@pytest.mark.parametrize('target', ['content', 'content_order'])
@pytest.mark.parametrize('plan', ['joint', 'oracle', 'flow'])
def test_span_lm_loads_and_runs_in_half_precision(
    tmp_path: Path, device: str, dtype: torch.dtype, conditioning: str, target: str, plan: str
) -> None:
    config = SpanLMConfig(
        vocab_size=V,
        embedding_size=D,
        hidden_size=8,
        num_hidden_layers=1,
        planner_layers=1,
        num_attention_heads=2,
        max_position_embeddings=8,
        span_length=4,
        conditioning=conditioning,
        target=target,
        plan=plan,
    )
    model = SpanLM(config, torch.randn(V, D))
    if plan == 'flow':
        model.fit_to_data(torch.randint(0, V, (4, 8)))
    model.save_pretrained(tmp_path)
    loaded = SpanLM.from_pretrained(tmp_path, dtype=dtype).to(device).eval()

    assert loaded.static_table.dtype == dtype
    ids = torch.randint(0, V, (2, 8), device=device)
    out = loaded(ids, labels=ids)
    assert out.logits is not None and out.logits.dtype == dtype
    assert out.loss is not None and bool(torch.isfinite(out.loss))

    if plan == 'flow':
        tokens, samples = loaded.generate(ids[:, :4], num_spans=1, flow_steps=2)
        assert tokens.shape == (2, 8)
        assert loaded.decode_spans(ids[:, :4], samples).shape == (2, 8)
        true_codes = loaded.target_code(loaded.span_codes(ids[:, 4:].view(2, 1, 4)))
        assert loaded.decode_spans(ids[:, :4], true_codes).shape == (2, 8)
