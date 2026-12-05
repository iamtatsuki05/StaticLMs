import json
import random
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM

import staticlm_research.train as train_module
from staticlm import StaticLMConfig, StaticLMForCausalLM
from staticlm.models.static_lm.modeling_static_lm import INPUT_EMBEDDINGS
from staticlm_research import input_variants
from staticlm_research.mixer_body import MixerBodyConfig, MixerStep, decode
from staticlm_research.rwkv8 import rosa, rosa_reference
from staticlm_research.train import INCOMPLETE, parse_arguments, train

V, D, H, LAYERS = 13, 4, 32, 3
VARIANTS: dict[str, tuple[str, dict[str, Any]]] = {
    'deep_embed_static': ('static', {'deep_embed': 'static'}),
    'deep_embed_learned': ('static_ids', {'deep_embed': 'learned', 'deep_embed_vocab': V}),
    'rosa_static': ('static_rosa', {}),
    'rosa_learned': ('static_rosa_learned', {}),
}
DEEP_EMBED = ('deep_embed_static', 'deep_embed_learned')
ADDED = {  # trained parameters each variant adds to the body and input it is built on
    'deep_embed_static': LAYERS * H * H,
    'deep_embed_learned': LAYERS * V * H,
    'rosa_static': D * H,
    'rosa_learned': V * H,
}


def published_rosa(x: list[int]) -> list[int]:
    """The function `ROSA` of RWKV-LM's `RWKV-8-ROSA.png` (BlinkDL, 2025-10-11; also on the RWKV wiki's architecture
    page), transcribed from the image with its names, one statement per line."""
    n = len(x)
    y = [-1] * n
    s = 2 * n + 1
    b: list[dict[int, int]] = [{} for _ in range(s)]
    c = [-1] * s
    d = [0] * s
    e = [-1] * s
    g = 0
    z = 1
    for i, t in enumerate(x):
        r = z
        z += 1
        b[r] = {}
        d[r] = d[g] + 1
        p = g
        while p != -1 and t not in b[p]:
            b[p][t] = r
            p = c[p]
        if p == -1:
            c[r] = 0
        else:
            q = b[p][t]
            if d[p] + 1 == d[q]:
                c[r] = q
            else:
                u = z
                z += 1
                b[u] = b[q].copy()
                d[u] = d[p] + 1
                c[u] = c[q]
                e[u] = e[q]
                while p != -1 and b[p][t] == q:
                    b[p][t] = u
                    p = c[p]
                c[q] = c[r] = u
        v = g = r
        a = -1
        while v != -1:
            if d[v] > 0 and e[v] >= 0:
                a = x[e[v] + 1]
                break
            v = c[v]
        y[i] = a
        v = g
        while v != -1 and e[v] < i:
            e[v] = i
            v = c[v]
    return y


@pytest.fixture(autouse=True)
def registered() -> Iterator[None]:
    """Register the research inputs and leave `INPUT_EMBEDDINGS` as it was, which another test checks unset."""
    saved = dict(INPUT_EMBEDDINGS)
    input_variants.register()
    yield
    INPUT_EMBEDDINGS.clear()
    INPUT_EMBEDDINGS.update(saved)


def _sequences(seed: int) -> Iterator[list[int]]:
    """Short sequences over small vocabularies, where long repeats and ties are common."""
    rng = random.Random(seed)
    for _ in range(400):
        vocabulary = rng.choice([2, 3, 5, 40])
        yield [rng.randrange(vocabulary) for _ in range(rng.randint(0, 60))]


def test_the_reference_automaton_is_the_published_one() -> None:
    for x in _sequences(0):
        assert rosa_reference(x) == published_rosa(x), x


def test_the_tensor_form_of_rosa_is_the_automaton() -> None:
    for x in _sequences(1):
        assert rosa(torch.tensor([x], dtype=torch.long))[0].tolist() == published_rosa(x), x


def test_rosa_reads_each_row_on_its_own() -> None:
    rows = torch.randint(0, 6, (7, 50))
    expected = torch.tensor([published_rosa(row) for row in rows.tolist()])
    assert torch.equal(rosa(rows, rows_per_pass=3), expected)


def test_rosa_predicts_the_token_after_the_latest_longest_match() -> None:
    #           0  1  2  3  4  5  6
    x = torch.tensor([[5, 7, 5, 8, 5, 7, 9]])
    # i=2 (5): longest earlier suffix "5" ends at 0 -> x1 = 7; i=4 (5): "5" latest at 2 -> x3 = 8;
    # i=5 (5 7): "5 7" ends at 1 -> x2 = 5; no earlier 7 at 1, 8 at 3, 9 at 6.
    assert rosa(x).tolist() == [[-1, -1, 7, -1, 8, 5, -1]]


def _model(variant: str | None, perturb: float = 0.0, seed: int = 0) -> StaticLMForCausalLM:
    """A small RWKV-7 StaticLM with `variant`'s input and body option (`None`: the reference), its body and input
    moved off their initialisation by `perturb` (DeepEmbed starts as no change)."""
    torch.manual_seed(seed)
    input_embedding, body = VARIANTS[variant] if variant else ('static', {})
    text_config = {
        'model_type': 'mixer_body',
        'mixers': ['rwkv7'] * LAYERS,
        'hidden_size': H,
        'head_dim': 16,
        'intermediate_size': 24,
        'ffn': 'rwkv',
        'lora_rank': 4,
        **body,
    }
    config = StaticLMConfig(
        vocab_size=V,
        embedding_size=D,
        input_embedding=input_embedding,
        output_embedding='learned',
        text_config=text_config,
    )
    model = StaticLMForCausalLM(config, torch.randn(V, D)).eval()
    with torch.no_grad():
        for p in model.parameters():
            if p.requires_grad:
                p.add_(torch.randn_like(p) * perturb)
    return model


def _trained(model: StaticLMForCausalLM) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


@pytest.mark.parametrize('variant', VARIANTS)
def test_a_variant_adds_the_trained_parameters_it_states(variant: str) -> None:
    assert _trained(_model(variant)) - _trained(_model(None)) == ADDED[variant]


def test_the_static_forms_add_no_rows_per_token() -> None:
    reference = {name for name, _ in _model(None).named_parameters()}
    for variant in ('deep_embed_static', 'rosa_static'):
        added = {name: tuple(p.shape) for name, p in _model(variant).named_parameters() if name not in reference}
        assert added and not any(V in shape for shape in added.values()), (variant, added)


@pytest.mark.parametrize('variant', DEEP_EMBED)
def test_deep_embed_starts_as_the_body_without_it(variant: str) -> None:
    x = torch.randint(0, V, (2, 21))
    with torch.no_grad():
        torch.testing.assert_close(_model(variant)(x).logits, _model(None)(x).logits, rtol=0, atol=0)


def test_the_option_is_off_by_default() -> None:
    assert MixerBodyConfig().deep_embed == ''
    names = {name for name, _ in _model(None).named_parameters()}
    assert not any('deep_embed' in name or 'rosa' in name for name in names)


@pytest.mark.parametrize('variant', VARIANTS)
def test_each_layer_keeps_the_reference_dtype_under_bf16_autocast(variant: str) -> None:
    def layer_dtypes(model: StaticLMForCausalLM) -> list[torch.dtype]:
        dtypes: list[torch.dtype] = []
        for layer in model.model.text_model.layers:
            layer.register_forward_hook(lambda module, args, out: dtypes.append(out.dtype))
        with torch.no_grad(), torch.autocast('cpu', dtype=torch.bfloat16):
            model(torch.randint(0, 4, (2, 24)))
        return dtypes

    assert layer_dtypes(_model(variant, perturb=0.1)) == layer_dtypes(_model(None, perturb=0.1))


@pytest.mark.parametrize('variant', VARIANTS)
def test_logits_do_not_depend_on_later_tokens(variant: str) -> None:
    model = _model(variant, perturb=0.3)
    x = torch.randint(0, 4, (2, 40))  # a small alphabet, so that ROSA finds matches
    changed = x.clone()
    changed[:, 20:] = (changed[:, 20:] + 1) % V
    with torch.no_grad():
        a, b = model(x).logits, model(changed).logits
    torch.testing.assert_close(a[:, :20], b[:, :20], rtol=0, atol=0)
    assert not torch.allclose(a[:, 20:], b[:, 20:])


@pytest.mark.parametrize('variant', DEEP_EMBED)
def test_deep_embed_decodes_one_step_at_a_time_as_the_whole_sequence(variant: str) -> None:
    model = _model(variant, perturb=0.3)
    x = torch.randint(0, V, (2, 37))
    with torch.no_grad():
        logits = model(x).logits
        torch.testing.assert_close(decode(MixerStep(model), x), logits, rtol=1e-4, atol=1e-4)
        for name, p in model.named_parameters():
            if 'deep_embed' in name:
                p.zero_()
        assert not torch.allclose(model(x).logits, logits)  # the multipliers took part


@pytest.mark.parametrize('variant', ['rosa_static', 'rosa_learned'])
def test_a_rosa_input_refuses_a_one_token_step(variant: str) -> None:
    with pytest.raises(ValueError, match='tokens before a position'):
        decode(MixerStep(_model(variant)), torch.randint(0, V, (1, 3)))


def test_a_learned_deep_embed_without_the_ids_is_refused() -> None:
    model = _model(None)
    config = model.config.get_text_config()
    config.deep_embed, config.deep_embed_vocab = 'learned', V
    body = type(model.model.text_model)(config)
    with pytest.raises(ValueError, match='needs an input that passes the token ids'):
        body(inputs_embeds=torch.zeros(1, 3, H))


@pytest.mark.parametrize('variant', VARIANTS)
def test_a_variant_survives_saving(variant: str, tmp_path: Path) -> None:
    model = _model(variant, perturb=0.3)
    model.save_pretrained(tmp_path)
    loaded = AutoModelForCausalLM.from_pretrained(tmp_path).eval()
    x = torch.randint(0, 4, (2, 30))
    with torch.no_grad():
        torch.testing.assert_close(loaded(x).logits, model(x).logits, rtol=0, atol=0)


@pytest.mark.parametrize('variant', VARIANTS)
def test_splitting_a_step_into_passes_does_not_change_its_gradient(variant: str) -> None:
    """The Trainer's accumulation: one pass of 8 rows against 4 passes of 2, each pass's mean loss over 4."""
    model = _model(variant, perturb=0.1).train()
    x = torch.randint(0, 4, (8, 33))

    def gradient(passes: int) -> list[torch.Tensor]:
        model.zero_grad()
        for rows in x.chunk(passes):
            (model(rows, labels=rows).loss / passes).backward()
        return [p.grad.clone() for p in model.parameters() if p.grad is not None]

    whole, split = gradient(1), gradient(4)
    assert len(whole) == len(split)
    for a, b in zip(whole, split, strict=True):
        torch.testing.assert_close(b, a, rtol=1e-4, atol=1e-6)


def _train_flags(train_config: dict[str, Any], tmp_path: Path, variant: str) -> dict[str, Any]:
    input_embedding, body = VARIANTS[variant]
    model_file = tmp_path / 'model.json'
    text_config = {
        'model_type': 'mixer_body',
        'mixers': ['rwkv7', 'rwkv7'],
        'hidden_size': H,
        'head_dim': 16,
        'intermediate_size': 32,
        'ffn': 'rwkv',
        'lora_rank': 4,
        'max_position_embeddings': 8,
        **{key: (40 if key == 'deep_embed_vocab' else value) for key, value in body.items()},
    }
    model_file.write_text(
        json.dumps(
            {
                'model_type': 'static_lm',
                'input_embedding': input_embedding,
                'output_embedding': 'learned',
                'text_config': text_config,
            }
        )
    )
    config = {key: value for key, value in train_config.items() if key not in ('model_type', 'config_overrides')}
    return config | {
        'config_name': str(model_file),
        'custom_lr_scheduler': None,
        'lr_scheduler_type': 'cosine_with_min_lr',
        'lr_scheduler_kwargs': '{"min_lr_rate":0.1}',
        'logging_steps': 4,
    }


def _parse(config: dict[str, Any]) -> Any:
    return parse_arguments(
        [arg for key, value in config.items() if value is not None for arg in (f'--{key}', str(value))]
    )


@pytest.mark.parametrize('variant', VARIANTS)
def test_a_run_stopped_twice_ends_with_the_weights_of_an_unbroken_run(
    variant: str, train_config: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _train_flags(train_config, tmp_path, variant)
    unbroken = train(_parse(config | {'output_dir': str(tmp_path / 'unbroken')}))
    broken = tmp_path / 'broken'
    stops = []
    for hours in (2.5 / 3600, 2.5 / 3600, 1.0):  # the clock passes 2.5 s at the third logging step of a job
        ticks = iter(range(10**6))
        clock = SimpleNamespace(monotonic=lambda ticks=ticks: float(next(ticks)), sleep=lambda s: None)
        monkeypatch.setattr(train_module, 'time', clock)
        train(_parse(config | {'output_dir': str(broken), 'max_train_hours': hours}))
        if (broken / INCOMPLETE).exists():
            stops.append((broken / INCOMPLETE).read_text())
    assert stops == ['12\n', '24\n']
    expected, got = load_file(unbroken / 'model.safetensors'), load_file(broken / 'model.safetensors')
    assert expected.keys() == got.keys()
    assert any('deep_embed' in name or 'rosa' in name for name in got)
    for name in expected:
        torch.testing.assert_close(got[name], expected[name], rtol=0, atol=0, msg=name)
