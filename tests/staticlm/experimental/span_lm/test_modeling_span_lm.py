from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn.functional as F
from huggingface_hub.errors import StrictDataclassClassValidationError
from transformers import AutoModel

from staticlm.experimental import SpanLM, SpanLMConfig
from staticlm.experimental.rescan.conditioning import ResidualConditioning

V, D, H, K, T = 23, 8, 16, 4, 16
PREDICTED_PLANS = ['joint', 'detach', 'free']


def make_model(**overrides: Any) -> SpanLM:
    torch.manual_seed(0)
    fields: dict[str, Any] = {'vocab_size': V, 'embedding_size': D, 'hidden_size': H, 'planner_layers': 1}
    fields |= {'num_hidden_layers': 1, 'max_position_embeddings': T, 'span_length': K}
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
        {'span_length': 3, 'max_position_embeddings': 12},
        {'max_position_embeddings': 18},
        {'conditioning': 'show_rows'},
        {'plan': 'mystery'},
        {'flow_unconditional': True},
    ],
    ids=['noise without oracle or flow', 'planner_only without joint', 'span shorter than 4', 'uneven spans',
         'show_rows', 'unknown plan', 'unconditional without flow'],
)  # fmt: skip
def test_config_rejects_invalid_combinations(overrides: dict[str, Any]) -> None:
    with pytest.raises(StrictDataclassClassValidationError):
        SpanLMConfig(**overrides)


def test_flow_realizer_reads_the_true_vector_and_adds_the_flow_loss() -> None:
    flow = make_model(plan='flow', plan_loss_weight=0.5)
    oracle = make_model(plan='oracle')
    oracle.load_state_dict({k: v for k, v in flow.state_dict().items() if k in oracle.state_dict()})
    x = torch.randint(0, V, (2, T))
    flow_logits, _ = run(flow, x)
    oracle_logits, ce = run(oracle, x)
    torch.testing.assert_close(flow_logits, oracle_logits)

    spans = x.view(2, -1, K)
    codes = flow.span_codes(spans)
    with torch.no_grad():
        torch.manual_seed(1)
        loss = flow(x, labels=x).loss
        torch.manual_seed(1)
        flow_loss = flow.flow.loss(flow.target_code(codes), flow.plan_context(spans, codes))
    assert loss is not None
    torch.testing.assert_close(loss, ce + 0.5 * flow_loss)


def test_fit_to_data_standardizes_the_span_vectors() -> None:
    model = make_model(plan='flow')
    x = torch.randint(0, V, (8, T))
    model.fit_to_data(x)
    code = model.target_code(model.span_codes(x.view(8, -1, K))).reshape(-1, 2 * D)
    torch.testing.assert_close(model.flow.code_mean, code.mean(dim=0))
    torch.testing.assert_close(model.flow.code_std, code.std(dim=0))


def test_unconditional_flow_has_no_planner() -> None:
    model = make_model(plan='flow', flow_unconditional=True)
    assert not any(name.startswith('planner.') for name, _ in model.named_parameters())
    spans = torch.randint(0, V, (2, T)).view(2, -1, K)
    assert torch.equal(model.plan_context(spans, model.span_codes(spans)), torch.zeros(2, T // K, H))


@pytest.mark.parametrize('target', ['content', 'content_order'])
def test_generate_decodes_the_sampled_vectors_after_the_prompt(target: str) -> None:
    model = make_model(plan='flow', target=target)
    prompt = torch.randint(0, V, (3, 2 * K))
    torch.manual_seed(0)
    tokens, samples = model.generate(prompt, num_spans=2, flow_steps=3)
    torch.manual_seed(0)
    again, _ = model.generate(prompt, num_spans=2, flow_steps=3)

    assert tokens.shape == (3, T) and samples.shape == (3, 2, 2 * D if target == 'content_order' else D)
    assert torch.equal(tokens[:, : 2 * K], prompt) and torch.equal(tokens, again)
    assert torch.equal(model.decode_spans(prompt, samples), tokens)


def test_decoded_tokens_are_the_realizers_greedy_choice() -> None:
    model = make_model(plan='flow')
    x = torch.randint(0, V, (2, T))
    true = model.target_code(model.span_codes(x.view(2, -1, K)))[:, 2:]
    tokens = model.decode_spans(x[:, : 2 * K], true)
    # While span s is decoded, it reads the vector it is decoded from, and every earlier span the true vector of its
    # tokens (as in the preliminary experiment). Read back that way, each token is the argmax at its position.
    decoded = model.span_codes(tokens.view(2, -1, K))
    for s in (2, 3):
        content, order = decoded.content.clone(), decoded.order.clone()
        content[:, s], order[:, s] = true[:, s - 2, :D], true[:, s - 2, D:]
        with torch.no_grad():
            logits = model.realizer_logits(tokens, decoded, content, order)
        assert torch.equal(logits[:, s * K : (s + 1) * K].argmax(dim=-1), tokens[:, s * K : (s + 1) * K])


def test_generate_needs_a_flow_plan() -> None:
    with pytest.raises(ValueError, match='needs plan=flow'):
        make_model().generate(torch.randint(0, V, (1, K)), num_spans=1, flow_steps=2)


def test_saved_flow_model_keeps_its_standardization(tmp_path: Path) -> None:
    model = make_model(plan='flow')
    model.fit_to_data(torch.randint(0, V, (8, T)))
    model.save_pretrained(tmp_path)
    loaded = AutoModel.from_pretrained(tmp_path)
    assert isinstance(loaded, SpanLM)
    assert torch.equal(loaded.flow.code_mean, model.flow.code_mean)
    assert torch.equal(loaded.flow.code_std, model.flow.code_std)


def test_flow_loss_depends_on_the_planner_context() -> None:
    model = make_model(plan='flow')
    x = torch.randint(0, V, (4, T))
    spans = x.view(4, -1, K)
    codes = model.span_codes(spans)
    target, context = model.target_code(codes), model.plan_context(spans, codes)

    def flow_loss(ctx: torch.Tensor) -> float:
        torch.manual_seed(0)  # same times and path noise for every context
        with torch.no_grad():
            return model.flow.loss(target, ctx).item()

    assert flow_loss(context) == flow_loss(context.clone())
    assert abs(flow_loss(context) - flow_loss(torch.zeros_like(context))) > 1e-4
    assert abs(flow_loss(context) - flow_loss(context.roll(1, dims=1))) > 1e-4
