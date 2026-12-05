"""The round-4 pilot 2 (`p1-arch-exploration-4.md` section 7): the Llama body whose continuation runs its top layer
only, its family and grid."""

import shlex
from typing import Any

import pytest
import torch
from transformers import DynamicCache

from staticlm import StaticLMConfig, StaticLMForCausalLM
from staticlm_research.deep_prompt import LlamaDeepPromptModel, as_llama, top_layer
from staticlm_research.scaling import ABLATION_FAMILIES, ARCH4_FAMILIES, FAMILIES, SIZE, Recipe, arch4_grid, main
from staticlm_research.sweep import expand

V, D, H, T, P = 40, 8, 32, 14, 5
COSINE_LLAMA = Recipe(
    'llama', 'code-main/research/config/model/lm_llama.json', schedule='cosine:0.1', lr_centre=4e-3, lr_exponent=0.0
)


def _text_config(model_type: str, **extra: object) -> dict[str, object]:
    return {
        'model_type': model_type,
        'hidden_size': H,
        'num_hidden_layers': 3,
        'num_attention_heads': 2,
        'num_key_value_heads': 2,
        'intermediate_size': 48,
        'max_position_embeddings': 16,
        'attention_dropout': 0.0,
        'vocab_size': 1,
        'bos_token_id': None,
        'eos_token_id': None,
        **extra,
    }


def _model(model_type: str = 'llama_deep_prompt', **extra: object) -> StaticLMForCausalLM:
    torch.manual_seed(0)
    if model_type == 'llama_deep_prompt':
        extra = {'split_min': 2, 'split_max': 9, 'eval_split': P, 'use_cache': False} | extra
    config = StaticLMConfig(vocab_size=V, embedding_size=D, text_config=_text_config(model_type, **extra))
    return StaticLMForCausalLM(config, torch.randn(V, D)).eval()


def _ids(seed: int, rows: int = 2) -> torch.Tensor:
    return torch.randint(0, V, (rows, T), generator=torch.Generator().manual_seed(seed))


def test_the_body_holds_the_llama_bodys_parameters() -> None:
    model, plain = _model(), _model('llama')
    assert isinstance(model.model.text_model, LlamaDeepPromptModel)
    assert [(n, p.shape) for n, p in model.named_parameters()] == [(n, p.shape) for n, p in plain.named_parameters()]
    for tensor, again in zip(model.parameters(), plain.parameters(), strict=True):
        assert torch.equal(tensor, again)


def test_the_prompt_is_the_llama_body_and_the_continuation_its_top_layer_over_the_inputs() -> None:
    model, ids = _model(), _ids(1)
    with torch.no_grad():
        logits = model(ids).logits
        plain = as_llama(model)(ids).logits
        top = top_layer(model)
        assert not torch.allclose(logits[:, P:], plain[:, P:])
        torch.testing.assert_close(logits[:, :P], plain[:, :P], rtol=0, atol=1e-6)
        # With the split at 0 every position is continuation: the top layer alone, over the input vectors.
        model.model.text_model.config.eval_split = 0
        torch.testing.assert_close(model(ids).logits, top(ids).logits, rtol=0, atol=1e-6)


def test_the_body_is_causal() -> None:
    model, ids = _model(), _ids(2)
    later = ids.clone()
    later[:, P + 3] = (later[:, P + 3] + 1) % V
    with torch.no_grad():
        before, after = model(ids).logits, model(later).logits
    torch.testing.assert_close(after[:, : P + 3], before[:, : P + 3], rtol=0, atol=1e-6)
    assert not torch.allclose(after[:, P + 3], before[:, P + 3])


def test_a_prompt_through_the_llama_body_then_the_top_layer_on_its_cache_decodes_as_the_whole_sequence() -> None:
    model, ids = _model(), _ids(3)
    plain, top = as_llama(model), top_layer(model)
    with torch.no_grad():
        whole = model(ids).logits
        cache = DynamicCache(config=plain.config)
        steps = [plain(ids[:, :P], cache=cache, use_cache=True).logits]
        # What generation keeps: the top layer's keys and values of the prompt, then of each continuation token.
        top_cache = DynamicCache(config=top.config)
        top_cache.layers[0] = cache.layers[-1]
        steps += [top(ids[:, t : t + 1], cache=top_cache, use_cache=True).logits for t in range(P, T)]
    torch.testing.assert_close(torch.cat(steps, dim=1), whole, rtol=0, atol=1e-5)
    assert top_cache.get_seq_length() == T


def test_the_views_share_the_weights_and_leave_the_model_as_it_was() -> None:
    model = _model()
    plain, top = as_llama(model), top_layer(model)
    layers = model.model.text_model.layers
    assert top.model.text_model.layers[0].self_attn.q_proj.weight is layers[-1].self_attn.q_proj.weight
    assert plain.model.text_model.layers[1].mlp.up_proj.weight is layers[1].mlp.up_proj.weight
    assert {id(p) for p in (*plain.parameters(), *top.parameters())} <= {id(p) for p in model.parameters()}
    assert isinstance(model.model.text_model, LlamaDeepPromptModel)
    assert model.config.get_text_config().model_type == 'llama_deep_prompt'
    assert [layer.self_attn.layer_idx for layer in layers] == [0, 1, 2]


def test_a_cache_is_refused() -> None:
    with pytest.raises(ValueError, match='decodes through as_llama and top_layer'):
        _model()(_ids(4), use_cache=True)


def test_compiled_training_draws_many_splits_in_one_graph() -> None:
    model, ids = _model(), _ids(7, rows=1)
    model.train()
    torch._dynamo.reset()
    counters = torch._dynamo.utils.counters
    counters.clear()
    run = torch.compile(model, backend='aot_eager')
    with torch.no_grad():
        plain = as_llama(model)(ids).logits
        seen = set()
        for seed in range(12):
            torch.manual_seed(seed)
            same = torch.isclose(run(ids).logits, plain, atol=1e-5).all(dim=-1)[0]
            seen.add(int(same.logical_not().nonzero()[0]))
    assert len(seen) > 3 and counters['stats']['unique_graphs'] == 1
    torch._dynamo.reset()


def test_training_draws_the_split_per_batch_inside_its_range() -> None:
    model, ids = _model(), _ids(5, rows=1)
    model.train()
    with torch.no_grad():
        plain = as_llama(model)(ids).logits
        seen = set()
        for seed in range(40):
            torch.manual_seed(seed)
            logits = model(ids).logits
            # The split is where the logits leave the Llama body's.
            same = torch.isclose(logits, plain, atol=1e-6).all(dim=-1)[0]
            seen.add(int(same.logical_not().nonzero()[0]))
    assert seen <= set(range(2, 10)) and len(seen) > 4


@pytest.mark.parametrize('compiled', [False, True], ids=['eager', 'compiled'])
def test_a_full_block_reaches_sdpa_without_a_mask(compiled: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[torch.Tensor | None, bool]] = []
    sdpa = torch.nn.functional.scaled_dot_product_attention

    def spy(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, attn_mask: Any = None, is_causal: bool = False,
            **kwargs: Any) -> torch.Tensor:  # fmt: skip
        calls.append((attn_mask, is_causal))
        return sdpa(query, key, value, attn_mask=attn_mask, is_causal=is_causal, **kwargs)

    monkeypatch.setattr(torch.nn.functional, 'scaled_dot_product_attention', spy)
    torch._dynamo.reset()
    model = _model()
    model.train()
    run = torch.compile(model, backend='aot_eager') if compiled else model
    ids = _ids(6, rows=3)
    run(input_ids=ids, labels=ids).loss.backward()
    torch._dynamo.reset()
    assert calls and all(mask is None and is_causal for mask, is_causal in calls)
    assert len(calls) == 3


def test_the_family_counts_as_the_llama_body_and_stays_out_of_the_ablation_table() -> None:
    assert set(ARCH4_FAMILIES) <= set(FAMILIES) and not set(ARCH4_FAMILIES) & set(ABLATION_FAMILIES)
    size = SIZE['S2']
    assert FAMILIES['llama-deepprompt'].trainable(size, 'llama') == FAMILIES['static'].trainable(size, 'llama')
    assert size.body('llama-deepprompt') == size.body('llama') == 3_149_056


def test_the_grid_runs_the_arm_and_the_frontier_at_round_3s_rates() -> None:
    arm = arch4_grid(['llama-deepprompt'], recipe=COSINE_LLAMA)
    frontier = arch4_grid(['static'], [SIZE['S0'], SIZE['S1']], recipe=COSINE_LLAMA)
    runs = {run.name.split('_', 3)[3]: run for grid in (arm, frontier) for run in expand(grid)}
    assert sorted(runs) == sorted(
        f'{family}_{size}_{rate}_s0'
        for family, size in (('llama-deepprompt', 'S2'), ('static', 'S0'), ('static', 'S1'))
        for rate in ('x0.5', 'x0.71')
    )
    flags = {name: shlex.split(run.flags) for name, run in runs.items()}
    for name, args in flags.items():
        rate = float(args[args.index('--learning_rate') + 1])
        assert rate == pytest.approx(4e-3 * {'x0.5': 0.5, 'x0.71': 0.71}[name.split('_')[2]])
    arm_flags = flags['llama-deepprompt_S2_x0.5_s0']
    assert arm_flags[arm_flags.index('--config_name') + 1] == (
        'code-main/research/config/model/arch4/lm_llama_deep_prompt.json'
    )
    assert arm_flags[arm_flags.index('--warmup_steps') + 1] == '194'  # round 3's S2


def test_the_grid_refuses_another_family(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(ValueError, match="families \\['twin'\\]"):
        arch4_grid(['twin'])
    with pytest.raises(SystemExit):
        main(['grid', 'arch4'])
    assert 'arch4 needs --families' in capsys.readouterr().err
