"""The RWKV-7 body (`mixer_body`) as staticlms holds it: a saved model loads with staticlms alone, and generates one
token at a time from a carried state (`MixerCache`) as its whole-sequence forward scores."""

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from huggingface_hub.errors import StrictDataclassClassValidationError

from staticlms import StaticLMConfig, StaticLMForCausalLM, StaticLMGenerator, StaticLMTextGenerator
from staticlms.models.mixer_body import MixerBody, MixerBodyConfig, MixerCache, MixerStep
from staticlms.models.mixer_body.modeling_mixer_body import CHUNK, dplr_chunked_from, dplr_step
from tests.test_text_generator import _guide
from tests.text_configs import SMALL_RWKV7
from tests.text_data import save_tokenizer

V, D = 13, 4


def _saved(directory: Path, text_config: dict[str, Any]) -> torch.Tensor:
    """Save a model with `text_config` as the research trainer saves one, its weights moved off their initialisation
    (exact ones and zeros would hide a wrong parameter), and return its logits of `_ids()`."""
    torch.manual_seed(0)
    config = StaticLMConfig(vocab_size=V, embedding_size=D, input_embedding='static', text_config=text_config)
    model = StaticLMForCausalLM(config, torch.randn(V, D)).eval()
    with torch.no_grad():
        for p in model.parameters():
            p.add_(torch.randn_like(p) * 1e-3)
    model.save_pretrained(directory)
    saved = json.loads((directory / 'config.json').read_text())
    assert saved['text_config']['model_type'] == 'mixer_body' and saved['architectures'] == ['StaticLMForCausalLM']
    with torch.no_grad():
        return model(_ids()).logits


def _ids() -> torch.Tensor:
    return torch.arange(2 * 21).reshape(2, 21) % V


def _run_alone(code: str, cwd: Path) -> subprocess.CompletedProcess[str]:
    """`code` in a new Python process that imports staticlms and not the research package."""
    prelude = 'import sys\nimport staticlms\n'
    epilogue = "\nassert 'staticlms_research' not in sys.modules\n"
    return subprocess.run(
        [sys.executable, '-c', prelude + code + epilogue], cwd=cwd, capture_output=True, text=True, check=False
    )


def test_a_saved_rwkv7_model_loads_and_scores_with_staticlms_alone(tmp_path: Path) -> None:
    expected = _saved(tmp_path / 'model', SMALL_RWKV7)
    code = (
        'import torch\n'
        'from staticlms import StaticLMForCausalLM\n'
        "model, info = StaticLMForCausalLM.from_pretrained('model', output_loading_info=True)\n"
        'assert not any(info.values()), info\n'
        'ids = torch.arange(2 * 21).reshape(2, 21) % 13\n'
        'with torch.no_grad():\n'
        "    torch.save(model.eval()(ids).logits, 'logits.pt')\n"
    )
    done = _run_alone(code, tmp_path)
    assert done.returncode == 0, done.stderr
    assert torch.equal(torch.load(tmp_path / 'logits.pt'), expected)


def test_a_research_mixer_is_refused_without_the_research_package(tmp_path: Path) -> None:
    config = StaticLMConfig(vocab_size=V, embedding_size=D, input_embedding='static', text_config=SMALL_RWKV7)
    text = config.to_dict()
    text['text_config']['mixers'] = ['conv', 'rwkv7']
    (tmp_path / 'model').mkdir()
    (tmp_path / 'model' / 'config.json').write_text(json.dumps(text))
    done = _run_alone("from staticlms import StaticLMConfig\nStaticLMConfig.from_pretrained('model')\n", tmp_path)
    assert done.returncode != 0
    assert "mixers must name mixers of ['rwkv7'], got ['conv', 'rwkv7']. conv: a research mixer" in done.stderr
    assert 'import staticlms_research' in done.stderr


def test_an_unknown_mixer_is_refused_without_naming_the_research_package() -> None:
    with pytest.raises(StrictDataclassClassValidationError, match=r"got \['rwkv8'\]") as refused:
        StaticLMConfig(vocab_size=V, embedding_size=D, text_config=SMALL_RWKV7 | {'mixers': ['rwkv8']})
    assert 'staticlms_research' not in str(refused.value)


def test_the_parameters_have_the_names_the_research_trainer_saved() -> None:
    # The names in model.safetensors of a run trained at the pinned commits (128 wide, 2 layers), less its input.
    names = ['ffn.key.weight', 'ffn.mu', 'ffn.value.weight', 'ffn_norm.weight', 'mixer_norm.weight'] + [
        f'mixer.{name}'
        for name in [
            'a0',
            'a_lora.down',
            'a_lora.up',
            'g_lora.down',
            'g_lora.up',
            'k_a',
            'k_k',
            'key.weight',
            'mu',
            'norm.bias',
            'norm.weight',
            'output.weight',
            'r_k',
            'receptance.weight',
            'value.weight',
            'w0',
            'w_lora.down',
            'w_lora.up',
        ]
    ]
    second = ['mixer.v0', 'mixer.v_lora.down', 'mixer.v_lora.up']
    expected = {f'model.text_model.layers.0.{n}' for n in names} | {
        f'model.text_model.layers.1.{n}' for n in names + second
    }
    config = StaticLMConfig(vocab_size=V, embedding_size=D, input_embedding='static', text_config=SMALL_RWKV7)
    saved = StaticLMForCausalLM(config, torch.randn(V, D)).state_dict()
    assert {name for name in saved if name.startswith('model.text_model.')} == expected | {
        'model.text_model.norm.weight'
    }


def test_the_one_token_step_scores_as_the_whole_sequence() -> None:
    torch.manual_seed(0)
    config = StaticLMConfig(vocab_size=V, embedding_size=D, input_embedding='static', text_config=SMALL_RWKV7)
    model = StaticLMForCausalLM(config, torch.randn(V, D)).eval()
    with torch.no_grad():
        for p in model.parameters():
            p.add_(torch.randn_like(p) * 0.3)  # off the initial zeros and ones, which would pass inputs through
        ids = torch.randint(0, V, (2, 21), generator=torch.Generator().manual_seed(1))
        step = MixerStep(model)
        states, scores = step.initial_states(2), []
        for t in range(ids.shape[1]):
            out = step(ids[:, t : t + 1], *states)
            scores.append(out[0])
            states = list(out[1:])
        expected = model(ids).logits
    assert expected.abs().max() > 1
    torch.testing.assert_close(torch.stack(scores, 1), expected, rtol=1e-4, atol=1e-5)


def test_learning_rate_multipliers_name_the_rwkv7_layers() -> None:
    config = StaticLMConfig(vocab_size=V, embedding_size=D, input_embedding='static', text_config=SMALL_RWKV7)
    modules = StaticLMForCausalLM(config, torch.randn(V, D)).component_modules()
    assert modules['body.rwkv7'] == ('model.text_model.layers.0', 'model.text_model.layers.1')


def _random_model(**text: object) -> StaticLMForCausalLM:
    """A model whose every parameter is moved off its initialisation: RWKV-7 starts many at exact zeros and ones
    (the output maps at zero), which would make each layer pass its input through and hide a wrong state."""
    torch.manual_seed(0)
    config = StaticLMConfig(vocab_size=V, embedding_size=D, input_embedding='static', text_config=SMALL_RWKV7 | text)
    model = StaticLMForCausalLM(config, torch.randn(V, D)).eval()
    with torch.no_grad():
        for p in model.parameters():
            p.add_(torch.randn_like(p) * 0.3)
    return model


def _cached_scores(model: StaticLMForCausalLM, ids: torch.Tensor, cuts: list[int]) -> torch.Tensor:
    """The scores of `ids` read in calls that end at `cuts` (and at the end), each call continuing the state."""
    cache, scores = MixerCache(), []
    with torch.no_grad():
        for start, end in zip([0, *cuts], [*cuts, ids.shape[1]], strict=True):
            hidden = model.model(ids[:, start:end], cache=cache, use_cache=True).last_hidden_state
            scores.append(model.lm_head(hidden, model.output_table))
    assert cache.get_seq_length() == ids.shape[1]
    return torch.cat(scores, dim=1)


@pytest.mark.parametrize(
    'cuts',
    [[21, 22, 23, 24, 25], [21, 40], [1, 2, 3, 19]],
    ids=['prompt-then-one-by-one', 'two-prompts', 'one-by-one-then-prompt'],
)
def test_scores_from_a_carried_state_are_those_of_the_whole_sequence(cuts: list[int]) -> None:
    # 21 and 19 positions: neither a multiple of the recurrence's chunks of 16.
    model = _random_model()
    ids = torch.randint(0, V, (2, 45), generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        expected = model(ids).logits

    got = _cached_scores(model, ids, cuts)

    assert expected.abs().max() > 1  # scores that a pass-through body would not give
    torch.testing.assert_close(got, expected, rtol=1e-4, atol=1e-5)


def test_each_row_of_a_batch_continues_as_it_would_alone() -> None:
    model = _random_model()
    ids = torch.randint(0, V, (3, 30), generator=torch.Generator().manual_seed(2))

    batch = _cached_scores(model, ids, [17, 18])

    for row in range(3):
        torch.testing.assert_close(batch[row : row + 1], _cached_scores(model, ids[row : row + 1], [17, 18]))


def test_the_torch_generator_picks_the_greedy_tokens_of_the_step_and_of_generate(tmp_path: Path) -> None:
    model = _random_model()
    model.save_pretrained(tmp_path)
    ids = torch.randint(0, V, (2, 21), generator=torch.Generator().manual_seed(3))
    step = MixerStep(model)
    with torch.no_grad():
        states = step.initial_states(2)
        for t in range(ids.shape[1]):
            out = step(ids[:, t : t + 1], *states)
            states = list(out[1:])
        stepped = []
        for _ in range(20):
            stepped.append(out[0].argmax(-1))
            out = step(stepped[-1][:, None], *states)
            states = list(out[1:])
        rereading = model.generate(
            ids, attention_mask=torch.ones_like(ids), max_new_tokens=20, do_sample=False, use_cache=False
        )

    out_ids = StaticLMGenerator.from_pretrained(str(tmp_path)).generate(ids, max_new_tokens=20)

    np.testing.assert_array_equal(out_ids[:, 21:], torch.stack(stepped, 1).numpy())
    np.testing.assert_array_equal(out_ids, rereading.numpy())
    assert len(set(out_ids[:, 21:].ravel().tolist())) > 1


def test_generate_with_a_cache_is_refused_with_the_supported_generator_named() -> None:
    model = _random_model()
    ids = torch.zeros(1, 3, dtype=torch.long)
    with pytest.raises(
        ValueError, match="generate with staticlms.StaticLMGenerator .backend 'torch'.*use_cache=False"
    ):
        model.generate(ids, max_new_tokens=2, do_sample=False, use_cache=True)


def test_a_carried_state_is_not_advanced_without_use_cache() -> None:
    model, cache = _random_model(), MixerCache()
    with torch.no_grad(), pytest.raises(ValueError, match='only with use_cache=True'):
        model.model(torch.zeros(1, 3, dtype=torch.long), cache=cache, use_cache=False)
    assert cache.get_seq_length() == 0


def test_positions_past_the_limit_are_refused_with_a_carried_state() -> None:
    model = _random_model(max_position_embeddings=16)
    cache = MixerCache()
    with torch.no_grad():
        model.model(torch.zeros(1, 10, dtype=torch.long), cache=cache, use_cache=True)
        model.model(torch.zeros(1, 6, dtype=torch.long), cache=cache, use_cache=True)
        with pytest.raises(ValueError, match='needs 17 positions, but the Transformer has max_position_embeddings=16'):
            model.model(torch.zeros(1, 1, dtype=torch.long), cache=cache, use_cache=True)


def test_the_text_generator_needs_add_start_token_for_a_model_of_the_research_trainer(tmp_path: Path) -> None:
    # The research trainer records no text_start_token_id: the caller says whether its texts began with [CLS].
    _random_model().save_pretrained(tmp_path)
    save_tokenizer(tmp_path, V)
    with pytest.raises(ValueError, match='records no text_start_token_id.*pass add_start_token true'):
        StaticLMTextGenerator.from_pretrained(str(tmp_path))

    text_generator = StaticLMTextGenerator.from_pretrained(str(tmp_path), add_start_token=True)

    assert text_generator('w1 w2', max_new_tokens=6)[0] == _guide(tmp_path, 'w1 w2', 6)[1]


@pytest.mark.parametrize(
    'device',
    ['cpu', *(['mps'] if torch.backends.mps.is_available() else []), *(['cuda'] if torch.cuda.is_available() else [])],
)
@pytest.mark.parametrize('dtype', [torch.bfloat16, torch.float16], ids=str)
def test_half_precision_runs_forward_prefill_step_and_mixer_step(dtype: torch.dtype, device: str) -> None:
    torch.manual_seed(0)
    config = StaticLMConfig(vocab_size=V, embedding_size=D, input_embedding='static', text_config=SMALL_RWKV7)
    reference = StaticLMForCausalLM(config, torch.randn(V, D)).eval()
    with torch.no_grad():
        for p in reference.parameters():
            p.add_(torch.randn_like(p) * 0.1)
    torch.manual_seed(0)
    half_cfg = StaticLMConfig(vocab_size=V, embedding_size=D, input_embedding='static', text_config=SMALL_RWKV7)
    half = StaticLMForCausalLM(half_cfg, torch.randn(V, D)).eval()
    with torch.no_grad():
        for p in half.parameters():
            p.add_(torch.randn_like(p) * 0.1)
    torch.nn.Module.to(half, device=device, dtype=dtype)
    ids_cpu = torch.randint(0, V, (2, 19), generator=torch.Generator().manual_seed(4))
    ids = ids_cpu.to(device)

    with torch.no_grad():
        expected = reference(ids_cpu).logits
        uncached = half(ids).logits
        cache = half.model.make_cache()
        assert isinstance(cache, MixerCache)
        prefill = half(ids[:, :17], cache=cache, use_cache=True).logits
        step1 = half(ids[:, 17:18], cache=cache, use_cache=True).logits
        step2 = half(ids[:, 18:19], cache=cache, use_cache=True).logits
        carried = torch.cat([prefill, step1, step2], dim=1)
        mixer_step = MixerStep(half)
        states = mixer_step.initial_states(2)
        stepped = []
        for t in range(ids.shape[1]):
            out = mixer_step(ids[:, t : t + 1], *states)
            stepped.append(out[0])
            states = list(out[1:])
        stepped_logits = torch.stack(stepped, 1)

    assert expected.abs().max() > 1
    assert uncached.dtype == carried.dtype == stepped_logits.dtype == dtype
    assert cache.states is not None
    assert all(state[1].dtype == torch.float32 for state in cache.states)
    assert [s.dtype for s in states if s.ndim == 4] == [torch.float32] * len(cache.states)
    torch.testing.assert_close(carried.cpu(), uncached.cpu(), rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(stepped_logits.cpu(), uncached.cpu(), rtol=1e-3, atol=1e-3)
    tol = 5e-2 if dtype == torch.bfloat16 else 1e-2
    torch.testing.assert_close(uncached.cpu().float(), expected, rtol=tol, atol=tol)
    torch.testing.assert_close(carried.cpu().float(), expected, rtol=tol, atol=tol)
    torch.testing.assert_close(stepped_logits.cpu().float(), expected, rtol=tol, atol=tol)


def test_empty_inputs_leave_a_carried_state_unchanged() -> None:
    model = _random_model()
    empty = torch.empty((2, 0), dtype=torch.long)
    cache = MixerCache()
    with torch.no_grad():
        assert model(empty).logits.shape == (2, 0, V)
        assert model.model(empty, cache=cache, use_cache=True).last_hidden_state.shape == (
            2,
            0,
            SMALL_RWKV7['hidden_size'],
        )
        assert cache.get_seq_length() == 0 and cache.states is None
        ids = torch.randint(0, V, (2, 7), generator=torch.Generator().manual_seed(5))
        first = model(ids[:, :4], cache=cache, use_cache=True).logits
        assert model(empty, cache=cache, use_cache=True).logits.shape == (2, 0, V)
        assert cache.get_seq_length() == 4
        rest = model(ids[:, 4:], cache=cache, use_cache=True).logits
        expected = model(ids).logits

    torch.testing.assert_close(torch.cat([first, rest], dim=1), expected, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize('head_dim', [0, 1, -2])
def test_head_dim_below_two_is_refused(head_dim: int) -> None:
    with pytest.raises((ValueError, StrictDataclassClassValidationError), match='head_dim must be at least 2'):
        config = MixerBodyConfig(**(SMALL_RWKV7 | {'hidden_size': 8, 'head_dim': head_dim}))
        config.validate_architecture()


def test_head_dim_two_initializes_finite_parameters() -> None:
    config = StaticLMConfig(
        vocab_size=V,
        embedding_size=D,
        input_embedding='static',
        text_config=SMALL_RWKV7 | {'hidden_size': 8, 'head_dim': 2},
    )
    model = StaticLMForCausalLM(config, torch.randn(V, D)).eval()
    assert all(torch.isfinite(p).all() for p in model.parameters())
    with torch.no_grad():
        assert torch.isfinite(model(torch.zeros(1, 5, dtype=torch.long)).logits).all()


@pytest.mark.parametrize('length', [CHUNK, 2 * CHUNK + 5, 0])
def test_polynomial_chunk_inverse_matches_triangular_solve(length: int) -> None:
    devices = ['cpu', *(['mps'] if torch.backends.mps.is_available() else [])]
    for device in devices:
        gen = torch.Generator().manual_seed(7)
        q = torch.randn(2, 2, length, 4, generator=gen).to(device)
        k = (torch.randn(2, 2, length, 4, generator=gen) / 2.0).to(device)
        v = torch.randn(2, 2, length, 4, generator=gen).to(device)
        log_w = (-0.5 * torch.sigmoid(torch.randn(2, 2, length, 4, generator=gen))).to(device)
        removal = torch.nn.functional.normalize(torch.randn(2, 2, length, 4, generator=gen), dim=-1).to(device)
        a = -removal
        b = removal * torch.sigmoid(torch.randn(2, 2, length, 4, generator=gen)).to(device)
        start = (torch.randn(2, 2, 4, 4, generator=gen) * 0.2).to(device)

        solved_out, solved_state = dplr_chunked_from(start, q, k, v, log_w, a, b, use_triangular_solve=True)
        poly_out, poly_state = dplr_chunked_from(start, q, k, v, log_w, a, b, use_triangular_solve=False)

        torch.testing.assert_close(poly_out, solved_out, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(poly_state, solved_state, rtol=1e-4, atol=1e-4)
        if length > 0 and device == 'cpu':
            state = start
            stepped = []
            for t in range(length):
                out_t, state = dplr_step(
                    state, q[:, :, t], k[:, :, t], v[:, :, t], log_w[:, :, t], a[:, :, t], b[:, :, t]
                )
                stepped.append(out_t)
            torch.testing.assert_close(poly_out, torch.stack(stepped, 2), rtol=1e-4, atol=1e-4)


def test_make_cache_checks_whether_all_mixers_are_rwkv7(monkeypatch: pytest.MonkeyPatch) -> None:
    model = _random_model()
    body = model.model.text_model
    assert isinstance(body, MixerBody)
    assert isinstance(body.make_cache(), MixerCache)
    assert isinstance(model.model.make_cache(), MixerCache)

    monkeypatch.setattr(body.layers[0], 'mixer', torch.nn.Identity())
    assert body.make_cache() is None
    assert model.model.make_cache() is None


def test_float64_preserves_state_dtype_and_default_float64_runs() -> None:
    model = _random_model().double().eval()
    ids = torch.randint(0, V, (2, CHUNK + 3))
    with torch.no_grad():
        uncached = model(ids).logits
        cache = model.model.make_cache()
        assert isinstance(cache, MixerCache)
        _ = model(ids[:, : CHUNK + 1], cache=cache, use_cache=True)
        assert cache.states is not None and cache.states[0][1].dtype == torch.float64
        _ = model(ids[:, CHUNK + 1 : CHUNK + 2], cache=cache, use_cache=True)
        assert cache.states is not None and cache.states[0][1].dtype == torch.float64

        stepper = MixerStep(model)
        states = stepper.initial_states(2)
        stepped = []
        for t in range(ids.shape[1]):
            out = stepper(ids[:, t : t + 1], *states)
            stepped.append(out[0])
            states = list(out[1:])
        torch.testing.assert_close(uncached, torch.stack(stepped, 1), rtol=1e-12, atol=1e-12)

    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        with torch.no_grad():
            assert model(ids).logits.dtype == torch.float64
    finally:
        torch.set_default_dtype(previous)
