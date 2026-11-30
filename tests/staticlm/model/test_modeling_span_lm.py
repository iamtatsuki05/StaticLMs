from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn.functional as F
from huggingface_hub.errors import StrictDataclassClassValidationError
from transformers import AutoModel

from staticlm import SpanLM, SpanLMConfig
from staticlm.model.conditioning import ResidualConditioning

V, D, H, K, T = 23, 8, 16, 4, 16
PREDICTED_PLANS = ['joint', 'detach', 'free']


def make_model(**overrides: Any) -> SpanLM:
    torch.manual_seed(0)
    fields: dict[str, Any] = {'vocab_size': V, 'static_dim': D, 'hidden_size': H, 'planner_layers': 1}
    fields |= {'num_layers': 1, 'max_positions': T, 'span_length': K}
    return SpanLM(SpanLMConfig(**fields | overrides), torch.randn(V, D)).eval()


def run(model: SpanLM, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    with torch.no_grad():
        out = model(x, labels=x)
    assert out.logits is not None and out.loss is not None
    return out.logits, out.loss


def changed_from(x: torch.Tensor, position: int) -> torch.Tensor:
    changed = x.clone()
    changed[:, position:] = (changed[:, position:] + 1) % V
    return changed


@pytest.mark.parametrize('plan', PREDICTED_PLANS)
@pytest.mark.parametrize('conditioning', ['raw', 'residual'])
@pytest.mark.parametrize('target', ['content', 'content_order'])
def test_predicted_plans_keep_every_position_causal(plan: str, conditioning: str, target: str) -> None:
    model = make_model(plan=plan, conditioning=conditioning, target=target)
    x = torch.randint(0, V, (2, T))
    for position in (2, 5, 9):  # inside the first, second and third span
        a, _ = run(model, x)
        b, _ = run(model, changed_from(x, position))
        torch.testing.assert_close(a[:, : position + 1], b[:, : position + 1])
        assert not torch.allclose(a[:, position + 1 :], b[:, position + 1 :])


def test_planner_sees_only_earlier_spans() -> None:
    model = make_model()
    x = torch.randint(0, V, (2, T))
    changed = changed_from(x, 2 * K)
    with torch.no_grad():
        a = model.predict_plan(x.view(2, -1, K), model.span_codes(x.view(2, -1, K)))
        b = model.predict_plan(changed.view(2, -1, K), model.span_codes(changed.view(2, -1, K)))
    torch.testing.assert_close(a[:, :3], b[:, :3])
    assert not torch.allclose(a[:, 3], b[:, 3])


def test_oracle_plan_reveals_only_the_current_span() -> None:
    # The true span vector holds the span's own tokens, so only spans before the change are unaffected.
    model = make_model(plan='oracle')
    x = torch.randint(0, V, (2, T))
    a, _ = run(model, x)
    b, _ = run(model, changed_from(x, 2 * K + 1))
    torch.testing.assert_close(a[:, : 2 * K], b[:, : 2 * K])
    assert not torch.allclose(a[:, 2 * K], b[:, 2 * K])


def test_residual_conditioning_subtracts_emitted_rows_within_the_span() -> None:
    model = make_model(plan='oracle', target='content')
    conditioning = model.content_conditioning
    assert isinstance(conditioning, ResidualConditioning)
    torch.nn.init.eye_(conditioning.sentence_proj.weight)
    x = torch.randint(0, V, (1, T))
    spans = x.view(1, -1, K)
    codes = model.span_codes(spans)
    captured: dict[str, torch.Tensor] = {}
    conditioning.register_forward_hook(lambda _m, _i, out: captured.__setitem__('out', out))
    run(model, x)
    rows = model.static_table[spans[0]]  # (S, K, D)
    for k in range(K):
        expected = codes.content[0] - rows[:, :k].sum(dim=1)
        torch.testing.assert_close(captured['out'][:, k, :D], expected)


@pytest.mark.parametrize('target', ['content', 'content_order'])
def test_joint_loss_is_cross_entropy_plus_weighted_regression(target: str) -> None:
    model = make_model(target=target, plan_loss_weight=0.5)
    x = torch.randint(0, V, (2, T))
    logits, loss = run(model, x)
    spans = x.view(2, -1, K)
    codes = model.span_codes(spans)
    with torch.no_grad():
        error = (model.predict_plan(spans, codes) - model.target_code(codes)) ** 2
    regression = error[..., :D].sum(-1).mean() + (error[..., D:].sum(-1).mean() if target == 'content_order' else 0)
    torch.testing.assert_close(loss, F.cross_entropy(logits.reshape(-1, V), x.reshape(-1)) + 0.5 * regression)


@pytest.mark.parametrize('plan', ['free', 'oracle'])
def test_unregressed_plans_train_on_cross_entropy_alone(plan: str) -> None:
    model = make_model(plan=plan)
    x = torch.randint(0, V, (2, T))
    logits, loss = run(model, x)
    torch.testing.assert_close(loss, F.cross_entropy(logits.reshape(-1, V), x.reshape(-1)))


@pytest.mark.parametrize(('plan', 'planner_learns_from_text'), [('joint', True), ('detach', False), ('free', True)])
def test_realizer_loss_reaches_the_planner_unless_detached(plan: str, planner_learns_from_text: bool) -> None:
    model = make_model(plan=plan).train()
    x = torch.randint(0, V, (2, T))
    logits = model(x).logits
    assert logits is not None
    F.cross_entropy(logits.reshape(-1, V), x.reshape(-1)).backward()
    grad = model.planner.sum_in.weight.grad
    assert (grad is not None and grad.abs().sum() > 0) == planner_learns_from_text


def test_plan_noise_applies_in_training_only() -> None:
    model = make_model(plan='oracle', plan_noise=0.3)
    x = torch.randint(0, V, (2, T))
    clean, _ = run(model, x)
    clean_again, _ = run(model, x)
    model.train()
    noisy, _ = run(model, x)
    torch.testing.assert_close(clean, clean_again)
    assert not torch.allclose(clean, noisy)


@pytest.mark.parametrize('target', ['content', 'content_order'])
def test_planner_only_has_no_realizer_and_returns_the_regression_loss(target: str) -> None:
    model = make_model(planner_only=True, target=target)
    x = torch.randint(0, V, (2, T))
    with torch.no_grad():
        out = model(x, labels=x)
    assert out.logits is None and out.loss is not None
    assert not any(
        name.startswith(('backbone.', 'lm_head.', 'token_embedding.')) for name, _ in model.named_parameters()
    )
    assert model.plan_head.out_features == (2 * D if target == 'content_order' else D)


def test_training_leaves_the_static_table_fixed() -> None:
    model = make_model().train()
    table = model.static_table.detach().clone()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.1, weight_decay=0.1)
    x = torch.randint(0, V, (4, T))
    for _ in range(3):
        optimizer.zero_grad()
        loss = model(x, labels=x).loss
        assert loss is not None
        loss.backward()
        optimizer.step()
    assert not model.static_table.requires_grad
    assert torch.equal(model.static_table, table)


@pytest.mark.parametrize(
    'overrides', [{}, {'plan': 'oracle', 'target': 'content', 'conditioning': 'raw'}, {'planner_only': True}]
)
def test_save_and_load_keep_outputs(tmp_path: Path, overrides: dict[str, Any]) -> None:
    model = make_model(**overrides)
    x = torch.randint(0, V, (2, T))
    model.save_pretrained(tmp_path)
    loaded = AutoModel.from_pretrained(tmp_path).eval()
    assert isinstance(loaded, SpanLM)
    with torch.no_grad():
        expected, actual = model(x, labels=x), loaded(x, labels=x)
    assert actual.loss is not None and expected.loss is not None
    assert torch.equal(actual.loss, expected.loss)
    if expected.logits is not None:
        assert actual.logits is not None and torch.equal(actual.logits, expected.logits)


@pytest.mark.parametrize(
    'overrides',
    [
        {'plan_noise': 0.3},
        {'planner_only': True, 'plan': 'free'},
        {'span_length': 3, 'max_positions': 12},
        {'max_positions': 18},
        {'conditioning': 'show_rows'},
        {'plan': 'mystery'},
    ],
    ids=['noise without oracle', 'planner_only without joint', 'span shorter than 4', 'uneven spans', 'show_rows',
         'unknown plan'],
)  # fmt: skip
def test_config_rejects_invalid_combinations(overrides: dict[str, Any]) -> None:
    with pytest.raises(StrictDataclassClassValidationError):
        SpanLMConfig(**overrides)
