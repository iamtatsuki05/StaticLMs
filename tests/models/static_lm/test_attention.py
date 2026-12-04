"""What reaches SDPA in a training step: a full block gets no mask and `is_causal`, also under `torch.compile`, which
lets SDPA run its flash kernel on a GPU; padding, packing and windowed attention keep their mask."""

from collections.abc import Iterator
from typing import Any

import pytest
import torch
import torch.nn.functional as F
from transformers import PreTrainedModel

from staticlm import StaticLMConfig, StaticLMForCausalLM, StaticLMForMaskedLM
from staticlm.models.static_lm.configuration_static_lm import DEFAULT_TEXT_CONFIG
from staticlm.models.static_lm.modeling_static_lm import FULL_BLOCK_SDPA

V, D, H, T = 23, 8, 16, 12
LLAMA = {
    'model_type': 'llama',
    'hidden_size': H,
    'num_hidden_layers': 2,
    'num_attention_heads': 2,
    'num_key_value_heads': 2,
    'intermediate_size': 32,
    'max_position_embeddings': 16,
    'vocab_size': 1,
    'bos_token_id': None,
    'eos_token_id': None,
}
BODIES: dict[str, tuple[type[PreTrainedModel], dict[str, Any], bool]] = {
    'gpt2': (
        StaticLMForCausalLM,
        DEFAULT_TEXT_CONFIG | {'n_embd': H, 'n_layer': 2, 'n_head': 2, 'n_positions': 16},
        True,
    ),
    'llama': (StaticLMForCausalLM, LLAMA, True),
    'lfm2': (
        StaticLMForCausalLM,
        LLAMA | {'model_type': 'lfm2', 'layer_types': ['conv', 'full_attention'], 'pad_token_id': None},
        True,
    ),
    'eurobert': (
        StaticLMForMaskedLM,
        LLAMA | {'model_type': 'eurobert', 'pad_token_id': 0, 'mask_token_id': 0},
        False,
    ),
}
"""Body -> model class, text_config, whether it attends causally: P1's bodies, the default GPT-2 and P2's encoder."""


def _model(body: str, text_config: dict[str, Any] | None = None) -> PreTrainedModel:
    torch.manual_seed(0)
    model_class, default, _ = BODIES[body]
    config = StaticLMConfig(vocab_size=V, embedding_size=D, text_config=text_config or default)
    model: PreTrainedModel = model_class(config, torch.randn(V, D)).train()
    return model


@pytest.fixture
def sdpa_calls(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[tuple[torch.Tensor | None, bool]]]:
    """The `attn_mask` and `is_causal` of every SDPA call, recorded where dynamo traces it under `torch.compile`."""
    calls: list[tuple[torch.Tensor | None, bool]] = []
    sdpa = F.scaled_dot_product_attention

    def spy(
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        is_causal: bool = False,
        **kwargs: Any,
    ) -> torch.Tensor:
        calls.append((attn_mask, is_causal))
        return sdpa(query, key, value, attn_mask=attn_mask, is_causal=is_causal, **kwargs)

    monkeypatch.setattr(F, 'scaled_dot_product_attention', spy)
    torch._dynamo.reset()
    yield calls
    torch._dynamo.reset()


def _step(model: PreTrainedModel, compiled: bool, **inputs: torch.Tensor) -> torch.Tensor:
    run = torch.compile(model, backend='aot_eager') if compiled else model
    loss = run(**inputs).loss
    loss.backward()
    return loss.detach()


def _block() -> torch.Tensor:
    return torch.randint(5, V, (3, T), generator=torch.Generator().manual_seed(1))


@pytest.mark.parametrize('compiled', [False, True], ids=['eager', 'compiled'])
@pytest.mark.parametrize('body', sorted(BODIES))
def test_a_full_block_reaches_sdpa_without_a_mask(
    sdpa_calls: list[tuple[torch.Tensor | None, bool]], body: str, compiled: bool
) -> None:
    model = _model(body)
    ids = _block()
    _step(model, compiled, input_ids=ids, labels=ids)

    assert sdpa_calls
    assert all(mask is None and is_causal == BODIES[body][2] for mask, is_causal in sdpa_calls)


@pytest.mark.parametrize('body', ['gpt2', 'llama', 'lfm2'])
def test_the_full_block_path_gives_the_masked_paths_loss_and_gradients(body: str) -> None:
    ids = _block()
    fast = _model(body)
    masked = _model(body)
    # transformers' own SDPA path, which under torch.compile hands SDPA a causal mask for the same block.
    masked.model.text_model.config._attn_implementation = 'sdpa'
    torch._dynamo.reset()
    losses = [_step(model, compiled=True, input_ids=ids, labels=ids) for model in (fast, masked)]

    torch.testing.assert_close(losses[0], losses[1], rtol=0, atol=1e-6)
    for (name, a), b in zip(fast.named_parameters(), masked.parameters(), strict=True):
        if a.grad is not None:
            torch.testing.assert_close(a.grad, b.grad, rtol=1e-5, atol=1e-6, msg=name)


@pytest.mark.parametrize('body', ['llama', 'lfm2'])
def test_a_padded_batch_keeps_its_mask(sdpa_calls: list[tuple[torch.Tensor | None, bool]], body: str) -> None:
    model = _model(body)
    ids = _block()
    mask = torch.ones_like(ids)
    mask[0, :4] = 0
    _step(model, True, input_ids=ids, attention_mask=mask, labels=ids)

    assert sdpa_calls
    assert all(mask is not None and not is_causal for mask, is_causal in sdpa_calls)


WINDOWED = {
    'sliding_window': LLAMA | {'model_type': 'mistral', 'sliding_window': 4},
    # A window stated by layer_types alone: Llama 4's chunked attention, which has no sliding_window.
    'layer_types': LLAMA
    | {
        'model_type': 'llama4_text',
        'attention_chunk_size': 4,
        'head_dim': 8,
        'num_local_experts': 1,
        'intermediate_size_mlp': 32,
        'no_rope_layers': [1, 1],
    },
}


@pytest.mark.parametrize('window', sorted(WINDOWED))
def test_a_windowed_transformer_keeps_its_mask(
    sdpa_calls: list[tuple[torch.Tensor | None, bool]], window: str
) -> None:
    model = _model('llama', WINDOWED[window])
    ids = _block()
    _step(model, True, input_ids=ids, labels=ids)

    assert model.model.text_model.config._attn_implementation == 'sdpa'
    assert sdpa_calls
    assert all(mask is not None for mask, _ in sdpa_calls)


def test_the_text_model_uses_the_full_block_attention_unless_another_is_asked_for() -> None:
    assert _model('llama').model.text_model.config._attn_implementation == FULL_BLOCK_SDPA
    config = StaticLMConfig(vocab_size=V, embedding_size=D, text_config=LLAMA)
    config._attn_implementation = 'eager'
    assert StaticLMForCausalLM(config, torch.randn(V, D)).model.text_model.config._attn_implementation == 'eager'


def _plain_sdpa(model: PreTrainedModel) -> PreTrainedModel:
    """The same weights on transformers' own SDPA attention, the path before `staticlm_sdpa`."""
    model.model.text_model.config._attn_implementation = 'sdpa'
    return model


@pytest.mark.parametrize('compiled', [False, True], ids=['eager', 'compiled'])
@pytest.mark.parametrize('body', sorted(BODIES))
def test_a_padded_evaluation_batch_scores_as_on_the_plain_sdpa_path(body: str, compiled: bool) -> None:
    ids = _block()
    mask = torch.ones_like(ids)
    mask[0, 7:] = 0  # rows of unequal length, right-padded, as an evaluation batch of texts
    mask[1, 9:] = 0
    labels = ids.masked_fill(mask == 0, -100)
    outputs = []
    for model in (_model(body).eval(), _plain_sdpa(_model(body).eval())):
        torch._dynamo.reset()
        run = torch.compile(model, backend='aot_eager') if compiled else model
        with torch.no_grad():
            outputs.append(run(input_ids=ids, attention_mask=mask, labels=labels))

    torch.testing.assert_close(outputs[0].logits, outputs[1].logits, rtol=0, atol=0)
    torch.testing.assert_close(outputs[0].loss, outputs[1].loss, rtol=0, atol=0)


@pytest.mark.parametrize('body', ['gpt2', 'llama', 'lfm2'])
def test_generation_from_left_padded_prompts_is_that_of_the_plain_sdpa_path(body: str) -> None:
    ids = _block()[:, :6]
    mask = torch.ones_like(ids)
    mask[0, :3] = 0
    tokens = []
    for model in (_model(body).eval(), _plain_sdpa(_model(body).eval())):
        assert isinstance(model, StaticLMForCausalLM)
        tokens.append(model.generate(ids, attention_mask=mask, max_new_tokens=4, do_sample=False))

    assert torch.equal(tokens[0], tokens[1])


def test_an_explicit_4d_mask_reaches_sdpa(sdpa_calls: list[tuple[torch.Tensor | None, bool]]) -> None:
    # The block model's mask (staticlm_research.block_diffusion): attention within blocks, given as a 4D mask.
    model = _model('llama')
    ids = _block()
    allowed = torch.ones(T, T, dtype=torch.bool).tril() | torch.block_diag(*[torch.ones(4, 4, dtype=torch.bool)] * 3)
    mask = torch.zeros(T, T).masked_fill(~allowed, torch.finfo(torch.float32).min)[None, None].expand(3, 1, T, T)
    _step(model, True, input_ids=ids, attention_mask=mask, labels=ids)

    assert sdpa_calls
    assert all(given is not None and torch.equal(given, mask) for given, _ in sdpa_calls)


@pytest.mark.parametrize('body', ['gpt2', 'llama', 'lfm2'])
def test_a_continuation_from_a_cache_without_a_mask_scores_as_the_whole_sequence(body: str) -> None:
    model = _model(body).eval()
    ids = _block()
    with torch.no_grad():
        whole = model(input_ids=ids).logits
        prefix = model(input_ids=ids[:, :5], use_cache=True)
        rest = model(input_ids=ids[:, 5:], cache=prefix.cache).logits

    torch.testing.assert_close(rest, whole[:, 5:], rtol=0, atol=1e-5)


@pytest.mark.parametrize('body', ['gpt2', 'llama', 'lfm2'])
def test_packed_positions_without_a_mask_score_as_on_the_plain_sdpa_path(body: str) -> None:
    ids = _block()
    positions = torch.arange(6).repeat(2)[None].expand(ids.shape[0], -1)
    logits = []
    for model in (_model(body).eval(), _plain_sdpa(_model(body).eval())):
        with torch.no_grad():
            logits.append(model(input_ids=ids, position_ids=positions, use_cache=False).logits)

    torch.testing.assert_close(logits[0], logits[1], rtol=0, atol=0)
