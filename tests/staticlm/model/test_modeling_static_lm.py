from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from huggingface_hub.errors import StrictDataclassClassValidationError
from transformers import AutoConfig, AutoModel

from staticlm import InputEmbedding, OutputEmbedding, StaticLM, StaticLMConfig
from staticlm.model.input_embeddings import INPUT_EMBEDDINGS
from staticlm.model.output_embeddings import StaticOutput

V, D, H, T = 23, 8, 16, 6
STATIC_INPUTS = ['static', 'static_small', 'static_unit']


def make_model(
    input_embedding: str = 'learned',
    num_layers: int = 1,
    table: torch.Tensor | None = None,
    output_embedding: str = 'learned',
) -> StaticLM:
    torch.manual_seed(0)
    config = StaticLMConfig(
        vocab_size=V,
        static_dim=D,
        hidden_size=H,
        num_layers=num_layers,
        max_positions=T,
        input_embedding=input_embedding,
        output_embedding=output_embedding,
    )
    return StaticLM(config, torch.randn(V, D) if table is None else table).eval()


def logits(model: StaticLM, x: torch.Tensor) -> torch.Tensor:
    with torch.no_grad():
        out = model(x).logits
    assert out is not None
    return out


def test_registry_covers_every_name() -> None:
    assert set(INPUT_EMBEDDINGS) == set(InputEmbedding)


@pytest.mark.parametrize('input_embedding', [e.value for e in InputEmbedding])
def test_loss_is_mean_cross_entropy_of_the_logits(input_embedding: str) -> None:
    model = make_model(input_embedding)
    x = torch.randint(0, V, (3, T))
    with torch.no_grad():
        out = model(x, labels=x)
    assert out.logits is not None and out.loss is not None
    assert out.logits.shape == (3, T, V)
    torch.testing.assert_close(out.loss, F.cross_entropy(out.logits.reshape(-1, V), x.reshape(-1)))


@pytest.mark.parametrize('input_embedding', [e.value for e in InputEmbedding])
@pytest.mark.parametrize('num_layers', [0, 2])
def test_logits_do_not_depend_on_later_tokens(input_embedding: str, num_layers: int) -> None:
    model = make_model(input_embedding, num_layers)
    x = torch.randint(0, V, (2, T))
    changed = x.clone()
    changed[:, 3:] = (changed[:, 3:] + 1) % V

    a, b = logits(model, x), logits(model, changed)

    # logits[:, t] predicts token t from the tokens before it, so positions up to 3 are unaffected.
    torch.testing.assert_close(a[:, :4], b[:, :4])
    assert not torch.allclose(a[:, 4:], b[:, 4:])


@pytest.mark.parametrize('input_embedding', STATIC_INPUTS)
def test_static_inputs_read_the_table(input_embedding: str) -> None:
    table = torch.randn(V, D)
    x = torch.randint(0, V, (2, T))
    shuffled = table.flip(0)  # same rows, given to other tokens
    assert not torch.allclose(
        logits(make_model(input_embedding, table=table), x), logits(make_model(input_embedding, table=shuffled), x)
    )


@pytest.mark.parametrize('input_embedding', ['learned', 'small_only'])
def test_learned_inputs_ignore_the_table(input_embedding: str) -> None:
    x = torch.randint(0, V, (2, T))
    table = torch.randn(V, D)
    torch.testing.assert_close(
        logits(make_model(input_embedding, table=table), x), logits(make_model(input_embedding, table=-table), x)
    )


def test_static_unit_is_static_on_rows_of_length_one() -> None:
    table = torch.randn(V, D)
    x = torch.randint(0, V, (2, T))
    unit = make_model('static_unit', table=table)
    scaled = make_model('static', table=F.normalize(table, dim=1))
    scaled.load_state_dict(unit.state_dict() | {'static_table': scaled.static_table})
    torch.testing.assert_close(logits(unit, x), logits(scaled, x))


@pytest.mark.parametrize('input_embedding', STATIC_INPUTS)
def test_training_leaves_the_static_table_fixed(input_embedding: str) -> None:
    model = make_model(input_embedding).train()
    table = model.static_table.detach().clone()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.1, weight_decay=0.1)
    x = torch.randint(0, V, (4, T))
    for _ in range(3):
        optimizer.zero_grad()
        loss = model(x, labels=x).loss
        assert loss is not None
        loss.backward()
        optimizer.step()

    assert not model.static_table.requires_grad and model.static_table.grad is None
    assert torch.equal(model.static_table, table)
    assert model.input_embedding.proj.weight.grad is not None


@pytest.mark.parametrize('input_embedding', [e.value for e in InputEmbedding])
def test_save_and_load_keep_logits(tmp_path: Path, input_embedding: str) -> None:
    model = make_model(input_embedding)
    x = torch.randint(0, V, (2, T))
    model.save_pretrained(tmp_path)

    loaded = StaticLM.from_pretrained(tmp_path).eval()
    auto = AutoModel.from_pretrained(tmp_path).eval()

    assert isinstance(AutoConfig.from_pretrained(tmp_path), StaticLMConfig)
    assert isinstance(auto, StaticLM)
    expected = logits(model, x)
    for other in (loaded, auto):
        torch.testing.assert_close(logits(other, x), expected, rtol=0, atol=0)


def test_config_rejects_unknown_input_embedding() -> None:
    with pytest.raises(StrictDataclassClassValidationError):
        StaticLMConfig(input_embedding='frozen')


def test_activation_checkpointing_needs_a_layer() -> None:
    with pytest.raises(ValueError, match='num_layers=0 has none'):
        make_model(num_layers=0).activation_checkpointing_enable()


def test_sample_keeps_the_prompt_and_follows_the_seed() -> None:
    model = make_model(num_layers=2)
    prompt = torch.randint(0, V, (3, 2))
    torch.manual_seed(0)
    tokens = model.sample(prompt, num_tokens=T - 2)
    torch.manual_seed(0)
    again = model.sample(prompt, num_tokens=T - 2)
    assert tokens.shape == (3, T) and torch.equal(tokens[:, :2], prompt) and torch.equal(tokens, again)


def test_sampling_at_a_tiny_temperature_is_greedy() -> None:
    model = make_model(num_layers=2)
    tokens = model.sample(torch.randint(0, V, (3, 1)), num_tokens=T - 1, temperature=1e-4)
    assert torch.equal(logits(model, tokens)[:, 1:].argmax(dim=-1), tokens[:, 1:])


@pytest.mark.parametrize(('num_tokens', 'temperature'), [(T, 1.0), (2, 0.0)])
def test_sample_rejects_bad_arguments(num_tokens: int, temperature: float) -> None:
    with pytest.raises(ValueError, match='temperature > 0'):
        make_model().sample(torch.randint(0, V, (1, 1)), num_tokens, temperature)


def train_steps(model: StaticLM, steps: int = 3) -> None:
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=0.1, weight_decay=0.1)
    x = torch.randint(0, V, (4, T))
    for _ in range(steps):
        optimizer.zero_grad()
        loss = model.train()(x, labels=x).loss
        assert loss is not None
        loss.backward()
        optimizer.step()
    model.eval()


def test_static_init_starts_as_static_and_then_trains_its_own_rows() -> None:
    table = torch.randn(V, D)
    x = torch.randint(0, V, (2, T))
    fixed = make_model('static', table=table)
    trained = make_model('static_init', table=table)
    trained.load_state_dict(fixed.state_dict(), strict=False)

    # Same computation before any update: the two differ only in whether the rows receive gradients.
    torch.testing.assert_close(logits(trained, x), logits(fixed, x), rtol=0, atol=0)

    train_steps(trained)
    rows = trained.input_embedding.rows_table
    assert isinstance(rows, torch.nn.Parameter)
    assert rows.requires_grad and not torch.equal(rows, table)
    assert not trained.static_table.requires_grad and torch.equal(trained.static_table, table)


def test_static_output_scores_against_the_fixed_rows() -> None:
    table = torch.randn(V, D)
    x = torch.randint(0, V, (2, T))
    model = make_model('learned', table=table, output_embedding='static')
    head = model.lm_head
    assert isinstance(head, StaticOutput)
    with torch.no_grad():
        head.bias.normal_()
        shifted = torch.cat([x.new_full((2, 1), V), x[:, :-1]], dim=1)
        states = model.backbone(model.input_embedding(shifted, table))
        expected = head.proj(states) @ table.T + head.bias

    torch.testing.assert_close(logits(model, x), expected)

    train_steps(model)
    assert torch.equal(model.static_table, table)
    assert not torch.allclose(logits(model, x), expected)


@pytest.mark.parametrize(
    ('input_embedding', 'output_embedding', 'trained'),
    [
        # W_e (V+1)H, lm_head VH + V
        ('learned', 'learned', (V + 1) * H + V * H + V),
        # P (DH + H), bos H; lm_head
        ('static', 'learned', D * H + H + H + V * H + V),
        ('static_init', 'learned', V * D + D * H + H + H + V * H + V),
        # proj (HD + D), bias V
        ('learned', 'static', (V + 1) * H + H * D + D + V),
        ('static', 'static', D * H + H + H + H * D + D + V),
        ('static_init', 'static', V * D + D * H + H + H + H * D + D + V),
    ],
)
def test_trained_parameter_counts(input_embedding: str, output_embedding: str, trained: int) -> None:
    model = make_model(input_embedding, num_layers=0, output_embedding=output_embedding)
    backbone = sum(p.numel() for p in model.backbone.parameters())
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) - backbone == trained


@pytest.mark.parametrize('input_embedding', ['static', 'static_init'])
def test_loaded_static_output_model_keeps_logits_and_which_rows_train(tmp_path: Path, input_embedding: str) -> None:
    model = make_model(input_embedding, output_embedding='static')
    train_steps(model)
    x = torch.randint(0, V, (2, T))
    model.save_pretrained(tmp_path)

    loaded = AutoModel.from_pretrained(tmp_path).eval()

    torch.testing.assert_close(logits(loaded, x), logits(model, x), rtol=0, atol=0)
    assert not loaded.static_table.requires_grad
    assert (input_embedding == 'static_init') == (loaded.input_embedding.rows_table is not None)
    if input_embedding == 'static_init':
        assert loaded.input_embedding.rows_table.requires_grad


def test_config_rejects_unknown_output_embedding() -> None:
    assert {e.value for e in OutputEmbedding} == {'learned', 'static'}
    with pytest.raises(StrictDataclassClassValidationError):
        StaticLMConfig(output_embedding='tied')
