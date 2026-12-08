import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from transformers import AutoModelForCausalLM

from staticlms import StaticLMConfig, StaticLMForCausalLM
from staticlms.models.mixer_body.modeling_mixer_body import (
    CHUNK,
    RWKV7_KERNELS,
    MixerBody,
    MixerBodyConfig,
    MixerCache,
    MixerStep,
    dplr_chunked,
    dplr_step,
    fla_rwkv7,
    heads,
    log_decay,
)
from staticlms.optimization import parameter_components
from staticlms_research.front_conv import LlamaFrontConvModel
from staticlms_research.mixer_body import body_parameters, decode, matched_intermediate
from staticlms_research.scaling import (
    ABLATION_FAMILIES,
    ARCH2_BODIES,
    ARCH2_CONFIG,
    ARCH2_FAMILIES,
    ARCH2_PROBES,
    ARCH2_RATES,
    FAMILIES,
    SIZE,
    SIZES,
    arch2_grid,
    lr_centre,
)
from staticlms_research.sweep import expand
from staticlms_research.train import parse_arguments, train
from tests.text_data import FIRST_WORD_ID

V, D, H = 13, 4, 32
BODIES = {
    'cd': (['conv', 'delta', 'conv', 'delta'], 'swiglu'),
    'rwkv7': (['rwkv7'] * 3, 'rwkv'),
    'mlstm': (['mlstm'] * 2, 'swiglu'),
    'hymba': (['hymba'] * 2, 'swiglu'),
}


def _model(body: str, perturb: float = 0.3, **text_overrides: Any) -> StaticLMForCausalLM:
    """A small model of `body`, its body's weights moved off their initialisation (some start at zero, which would
    hide a wrong state)."""
    torch.manual_seed(0)
    mixers, ffn = BODIES[body]
    text_config = {
        'model_type': 'mixer_body',
        'mixers': mixers,
        'hidden_size': H,
        'head_dim': 16,
        'intermediate_size': 24,
        'ffn': ffn,
        'lora_rank': 4,
        **text_overrides,
    }
    config = StaticLMConfig(
        vocab_size=V,
        embedding_size=D,
        input_embedding='static_small',
        output_embedding='learned',
        text_config=text_config,
    )
    model = StaticLMForCausalLM(config, torch.randn(V, D)).eval()
    with torch.no_grad():
        for p in model.model.text_model.parameters():
            p.add_(torch.randn_like(p) * perturb)
    return model


@pytest.mark.parametrize('length', [1, CHUNK - 1, CHUNK, 3 * CHUNK + 5])
def test_the_chunked_recurrence_is_the_step_recurrence(length: int) -> None:
    generator = torch.Generator().manual_seed(0)

    def r(*shape: int) -> torch.Tensor:
        return torch.randn(*shape, generator=generator, dtype=torch.float64)

    q, k, v = r(2, 3, length, 8), r(2, 3, length, 8) / 8**0.5, r(2, 3, length, 5)
    log_w = -0.6 * torch.sigmoid(r(2, 3, length, 8))
    removal = torch.nn.functional.normalize(r(2, 3, length, 8), dim=-1)
    a, b = -removal, removal * torch.sigmoid(r(2, 3, length, 8))
    state = torch.zeros(2, 3, 5, 8, dtype=torch.float64)
    expected = []
    for t in range(length):
        out, state = dplr_step(state, q[:, :, t], k[:, :, t], v[:, :, t], log_w[:, :, t], a[:, :, t], b[:, :, t])
        expected.append(out)
    # dplr_chunked computes in float32 whatever its inputs.
    got = dplr_chunked(q, k, v, log_w, a, b)
    torch.testing.assert_close(got.double(), torch.stack(expected, 2), rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize('body', BODIES)
def test_a_body_builds_from_text_config_and_survives_saving(body: str, tmp_path: Path) -> None:
    model = _model(body)
    assert isinstance(model.model.text_model, MixerBody)
    model.save_pretrained(tmp_path)
    loaded = AutoModelForCausalLM.from_pretrained(tmp_path).eval()
    x = torch.randint(0, V, (2, 7))
    assert model(x).logits.shape == (2, 7, V)
    torch.testing.assert_close(loaded(x).logits, model(x).logits, rtol=0, atol=0)


@pytest.mark.parametrize('body', BODIES)
def test_logits_do_not_depend_on_later_tokens(body: str) -> None:
    model = _model(body)
    x = torch.randint(0, V, (2, 2 * CHUNK + 3))
    changed = x.clone()
    changed[:, 20:] = (changed[:, 20:] + 1) % V
    with torch.no_grad():
        a, b = model(x).logits, model(changed).logits
    torch.testing.assert_close(a[:, :20], b[:, :20], rtol=0, atol=0)
    assert not torch.allclose(a[:, 20:], b[:, 20:])


@pytest.mark.parametrize('body', BODIES)
def test_one_step_at_a_time_gives_the_logits_of_the_whole_sequence(body: str) -> None:
    model = _model(body)
    x = torch.randint(0, V, (2, 2 * CHUNK + 5))
    with torch.no_grad():
        torch.testing.assert_close(decode(MixerStep(model), x), model(x).logits, rtol=1e-4, atol=1e-4)


def test_an_mlstm_with_open_input_gates_decodes_as_its_whole_sequence() -> None:
    # Gates at their initialisation (-10) keep the denominator at its floor exp(-m); opened, |n^T q| takes over.
    model = _model('mlstm', perturb=0.05)
    body: Any = model.model.text_model
    with torch.no_grad():
        for layer in body.layers:
            layer.mixer.gates.bias[: layer.mixer.heads] = 4.0
        x = torch.randint(0, V, (2, 2 * CHUNK + 5))
        torch.testing.assert_close(decode(MixerStep(model), x), model(x).logits, rtol=1e-4, atol=1e-4)
        # The test covers the branch where the normaliser sets the denominator, |n^T q| > exp(-m), at most positions.
        mixer = body.layers[0].mixer
        h = body.layers[0].mixer_norm(model.model.input_embedding(x, model.model.input_table))
        state, normaliser_wins = mixer.initial_state(h[:, 0]), []
        for t in range(x.shape[1]):
            convolved, _ = mixer.conv.step(h[:, t], state[:1])
            q = heads(mixer.qk_proj(convolved).chunk(2, dim=-1)[0], mixer.qk) * mixer.qk**-0.5
            _, state = mixer.step(h[:, t], state, {})
            n, m = state[2], state[3]
            normaliser_wins.append((q * n).sum(-1).abs() > torch.exp(-m))
    assert torch.stack(normaliser_wins).float().mean() > 0.5


def _perturbed_mixer(mixers: list[str]) -> Any:
    torch.manual_seed(1)
    config = MixerBodyConfig(mixers=mixers, hidden_size=H, head_dim=16, intermediate_size=24, lora_rank=4)
    mixer: Any = MixerBody(config).layers[0].mixer
    with torch.no_grad():
        for p in mixer.parameters():
            p.add_(torch.randn_like(p) * 0.3)
    return mixer


def test_rwkv7_is_the_papers_recurrence_written_out() -> None:
    """Eqs. 3-22 of arXiv 2503.14456, one position at a time, against the mixer's chunked forward."""
    m = _perturbed_mixer(['rwkv7'])
    x = torch.randn(2, 2 * CHUNK + 3, H)
    heads, n = H // 16, 16
    with torch.no_grad():
        expected = m(x, {})
        state = torch.zeros(2, heads, n, n)
        previous = torch.zeros(2, H)
        outputs = []
        for t in range(x.shape[1]):
            xt = x[:, t]
            xr, xw, xk, xv, xa, xg = (xt + (previous - xt) * mu for mu in m.mu)
            previous = xt
            r, k, v = m.receptance(xr), m.key(xk), m.value(xv)
            w = torch.exp(
                -torch.exp(torch.tensor(-0.5)) * torch.sigmoid(m.w0 + torch.tanh(xw @ m.w_lora.down) @ m.w_lora.up)
            )
            a = torch.sigmoid(m.a0 + xa @ m.a_lora.down @ m.a_lora.up)
            g = torch.sigmoid(xg @ m.g_lora.down) @ m.g_lora.up
            kk = torch.nn.functional.normalize((k * m.k_k).view(2, heads, n), dim=-1)
            k = k * (1 + (a - 1) * m.k_a)
            vh, kh, rh, ah, wh = (t_.view(2, heads, n) for t_ in (v, k, r, a, w))
            transition = torch.diag_embed(wh) - kk[..., :, None] * (ah * kk)[..., None, :]
            state = state @ transition + vh[..., :, None] * kh[..., None, :]
            o = (state @ rh[..., None])[..., 0]
            o = torch.nn.functional.group_norm(o.reshape(2, H), heads, m.norm.weight, m.norm.bias, eps=64e-5)
            bonus = ((rh * kh * m.r_k).sum(-1, keepdim=True) * vh).reshape(2, H)
            outputs.append(m.output((o + bonus) * g))
    torch.testing.assert_close(expected, torch.stack(outputs, 1), rtol=1e-4, atol=1e-4)


def test_delta_is_the_gated_delta_rule_written_out() -> None:
    """S_t = S_{t-1} diag(w_t) (I - beta_t k_t k_t^T) + beta_t v_t k_t^T, o_t = S_t q_t / sqrt(d), per head."""
    m = _perturbed_mixer(['delta'])
    x = torch.randn(2, 2 * CHUNK + 3, H)
    heads, n = H // 16, 16
    eye = torch.eye(n)
    with torch.no_grad():
        expected = m(x, {})
        state = torch.zeros(2, heads, n, n)
        outputs = []
        for t in range(x.shape[1]):
            xt = x[:, t]
            q, k, v = (u.view(2, heads, n) for u in m.qkv(xt).chunk(3, dim=-1))
            q, k = torch.nn.functional.normalize(q, dim=-1), torch.nn.functional.normalize(k, dim=-1)
            beta = torch.sigmoid(m.beta(xt))[..., None]
            w = torch.exp(
                -torch.exp(torch.tensor(-0.5)) * torch.sigmoid(m.w0 + torch.tanh(xt @ m.w_lora.down) @ m.w_lora.up)
            )
            erase = eye - beta[..., None] * k[..., :, None] * k[..., None, :]
            state = (
                state @ torch.diag_embed(w.view(2, heads, n)) @ erase
                + beta[..., None] * v[..., :, None] * k[..., None, :]
            )
            o = (state @ q[..., None])[..., 0].reshape(2, H) / n**0.5
            outputs.append(m.out_proj(m.norm(o) * torch.sigmoid(m.gate(xt))))
    torch.testing.assert_close(expected, torch.stack(outputs, 1), rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize('body', BODIES)
def test_the_exported_step_scores_as_the_model(body: str, tmp_path: Path) -> None:
    for module in ('onnx', 'onnxruntime', 'onnxscript'):  # the onnx extra
        pytest.importorskip(module)
    sys.path.insert(0, str(Path(__file__).parents[1] / 'tools'))
    from mixer_step_onnx import MixerRunner, export_step, session

    model = _model(body, perturb=0.05)
    step = MixerStep(model).eval()
    path = tmp_path / 'step.onnx'
    export_step(step, path)
    # Past 64 positions, where the runner first grows `hymba`'s cache buffers.
    x = torch.randint(0, V, (3, 70))
    runner = MixerRunner(session(path, 1), step, 3)
    scores = np.stack([runner.logits(x[:, t : t + 1].numpy()) for t in range(x.shape[1])], axis=1)
    with torch.no_grad():
        np.testing.assert_allclose(scores, model(x).logits.numpy(), rtol=1e-4, atol=1e-4)


def test_padding_and_a_cache_are_refused() -> None:
    model = _model('cd')
    x = torch.randint(0, V, (1, 4))
    with pytest.raises(ValueError, match='keeps its state in a MixerCache.*StaticLMGenerator'):
        model(x, use_cache=True)
    with pytest.raises(ValueError, match='padding'):
        model(x, attention_mask=torch.tensor([[1, 1, 1, 0]]))


def test_unknown_mixers_are_refused() -> None:
    with pytest.raises(Exception, match='mixers must name'):
        MixerBodyConfig(mixers=['conv', 'attention'])


def test_an_unknown_rwkv7_kernel_is_refused() -> None:
    with pytest.raises(Exception, match='rwkv7_kernel must be one of'):
        MixerBodyConfig(mixers=['rwkv7'], rwkv7_kernel='triton')


def test_the_fla_kernel_without_fla_says_what_to_install(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, 'fla.ops.rwkv7', None)
    x = torch.randn(1, 4, 2, 16)
    with pytest.raises(ImportError, match=r"pip install 'fla-core>=0.6.0,<0.7'"):
        fla_rwkv7(x, x, x, -x.abs(), x, x)


def test_a_body_set_to_fla_saves_its_kernel_and_scores_on_a_cpu_as_the_plain_body(tmp_path: Path) -> None:
    """The kernel is recorded in the saved config; off CUDA the body runs the plain kernel, so a model trained with
    FLA scores and decodes on a CPU without FLA."""
    model = _model('rwkv7', rwkv7_kernel='fla')
    model.save_pretrained(tmp_path)
    assert json.loads((tmp_path / 'config.json').read_text())['text_config']['rwkv7_kernel'] == 'fla'
    loaded = AutoModelForCausalLM.from_pretrained(tmp_path).eval()
    assert loaded.config.text_config.rwkv7_kernel == 'fla'
    plain = _model('rwkv7')
    plain.load_state_dict(model.state_dict())
    x = torch.randint(0, V, (2, 2 * CHUNK + 5))
    with torch.no_grad():
        torch.testing.assert_close(loaded(x).logits, plain(x).logits, rtol=0, atol=0)
        torch.testing.assert_close(decode(MixerStep(loaded), x), plain(x).logits, rtol=1e-4, atol=1e-4)


def _fla_runs() -> bool:
    try:
        import fla.ops.rwkv7  # noqa: F401
    except ImportError:
        return False
    return torch.cuda.is_available()


def _relative(got: torch.Tensor, expected: torch.Tensor) -> float:
    return float((got.float() - expected.float()).norm() / expected.float().norm())


def _train_step(
    model: StaticLMForCausalLM, x: torch.Tensor, compiled: bool = False
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """The logits and the parameters' gradients of one step under bf16 autocast, as the grid trains."""
    run: Any = torch.compile(model) if compiled else model
    with torch.autocast('cuda', dtype=torch.bfloat16):
        out = run(x, labels=x)
    out.loss.backward()
    return out.logits, {n: p.grad for n, p in model.named_parameters() if p.grad is not None and p.grad.any()}


FLA_TEST = pytest.mark.skipif(
    not _fla_runs(), reason="FLA's chunk_rwkv7 is a Triton kernel: it needs CUDA and fla-core"
)
FLA_TIMEOUT = pytest.mark.timeout(900)  # Triton compiles and tunes the kernels for each new shape
FLA_LENGTHS = pytest.mark.parametrize('length', [10, 133], ids=['shorter-than-a-chunk', 'across-8-chunk-edges'])


@FLA_TEST
@FLA_TIMEOUT
@pytest.mark.parametrize('compiled', [False, True], ids=['eager', 'compiled'])
@FLA_LENGTHS
def test_the_fla_kernel_trains_as_the_plain_kernel(
    length: int, compiled: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Logits and every gradient of a 3-layer RWKV-7 body under bf16 autocast, as the grid trains it: FLA's kernel
    (bf16 inputs, chunks of 16; eager and under torch.compile, which stops at FLA's call) against `dplr_chunked`
    (float32, chunks of 16), from the same weights. Under bf16 autocast a change as small as rounding the
    recurrence's inputs to bf16 moves the logits by about 1% and some gradients by 4-7% (measured on an A100), so
    the bound is that change itself: the plain kernel fed the same bf16-rounded inputs. FLA may differ from the plain
    kernel by at most 2x that in the logits and in the median gradient. FLA measured on an A100 at seeds 0-3:
    1.04-1.54x (logits) and 0.93-1.94x (median gradient; seed 0, this test's: 1.04-1.08x and 0.93-0.95x); a sign
    error or swapped a and b reach 2.7-15x (defects put into the plain kernel on a CPU). This test checks that FLA
    stays at the size of bf16 rounding and catches those; errors at chunk edges (1.4-1.9x here) are the float32
    test's to catch."""
    models = {}
    for kernel in RWKV7_KERNELS:
        torch.manual_seed(0)
        models[kernel] = _model('rwkv7', rwkv7_kernel=kernel, hidden_size=128, head_dim=64).train()
        torch.nn.Module.cuda(models[kernel])
    models['fla'].load_state_dict(models['dplr_chunked'].state_dict())
    x = torch.randint(0, V, (4, length), device='cuda')
    logits, grads = _train_step(models['dplr_chunked'], x)
    fla_logits, fla_grads = _train_step(models['fla'], x, compiled)
    models['dplr_chunked'].zero_grad()

    def rounded(*inputs: torch.Tensor) -> torch.Tensor:
        q, k, v, a, b = (inputs[i].to(torch.bfloat16) for i in (0, 1, 2, 4, 5))
        return dplr_chunked(q, k, v, inputs[3], a, b)

    monkeypatch.setattr('staticlms.models.mixer_body.modeling_mixer_body.dplr_chunked', rounded)
    rounded_logits, rounded_grads = _train_step(models['dplr_chunked'], x)
    assert fla_grads.keys() == grads.keys()
    assert _relative(fla_logits, logits) < 2 * _relative(rounded_logits, logits)
    fla_errors = sorted(_relative(fla_grads[n], grads[n]) for n in grads)
    rounded_errors = sorted(_relative(rounded_grads[n], grads[n]) for n in grads)
    assert fla_errors[len(grads) // 2] < 2 * rounded_errors[len(grads) // 2]


@FLA_TEST
@FLA_TIMEOUT
@FLA_LENGTHS
def test_the_fla_kernel_in_float32_is_the_chunked_recurrence(length: int) -> None:
    """The recurrence alone in float32, outputs and the gradients of all six inputs; tolerance 2e-3 relative (the
    kernel's tensor-core products round to TF32, 2^-11 = 4.9e-4). This test catches a wrong chunk edge (a state
    carried one position off, or a chunk's first position dropped: 0.29-0.39 at 133 positions) and a wrong sign
    (about 2), measured with defects put into the plain kernel."""
    generator = torch.Generator(device='cuda').manual_seed(0)
    shape = (2, 3, length, 64)

    def r() -> torch.Tensor:
        return torch.randn(shape, generator=generator, device='cuda')

    removal = torch.nn.functional.normalize(r(), dim=-1)
    inputs = [r() * 0.5, r() * 0.5 / 8, r(), log_decay(r()), -removal, removal * torch.sigmoid(r())]
    plain = [t.clone().requires_grad_() for t in inputs]
    fused = [t.clone().requires_grad_() for t in inputs]
    expected = dplr_chunked(*plain)
    got = fla_rwkv7(*(t.transpose(1, 2) for t in fused)).transpose(1, 2)
    assert _relative(got, expected) < 2e-3
    weight = torch.randn(expected.shape, generator=generator, device='cuda')
    (expected * weight).sum().backward()
    (got * weight).sum().backward()
    for name, p, f in zip(('q', 'k', 'v', 'log_w', 'a', 'b'), plain, fused, strict=True):
        assert p.grad is not None and f.grad is not None
        assert _relative(f.grad, p.grad) < 2e-3, name


@pytest.mark.parametrize('body', ARCH2_BODIES)
@pytest.mark.parametrize('size', SIZES, ids=lambda size: size.name)
def test_each_round2_body_holds_the_llama_bodys_count(body: str, size) -> None:  # type: ignore[no-untyped-def]
    target = size.body('llama')
    assert abs(size.body(body) - target) / target < 0.001
    config = size.arch2_text_config(body)
    width = config['intermediate_size']
    assert config['mixers'] == ARCH2_BODIES[body][0](size.n_layer)
    # The width is the nearest: one wider or narrower is no nearer.
    fields = {k: v for k, v in config.items() if k != 'model_type'}
    for other in (width - 1, width + 1):
        assert abs(body_parameters(MixerBodyConfig(**fields | {'intermediate_size': other})) - target) >= abs(
            size.body(body) - target
        )
    assert matched_intermediate({k: config[k] for k in ('mixers', 'hidden_size', 'ffn')}, target) == width


def test_the_round2_config_files_are_the_generators() -> None:
    root = Path(__file__).parents[2]
    for body in ARCH2_BODIES:
        for size in SIZES:
            path = root / ARCH2_CONFIG.format(body=body).format(size=size.name)
            assert json.loads(path.read_text()) == size.arch2_config(body)


def test_the_round2_families_stay_out_of_the_ablation_table() -> None:
    assert set(ARCH2_FAMILIES) == {f'{body}{suffix}' for body in ARCH2_BODIES for suffix in ('', '-twin')}
    assert not (set(ARCH2_FAMILIES) | set(ARCH2_PROBES) | {'llama-twin'}) & set(ABLATION_FAMILIES)
    assert set(ARCH2_PROBES) == {'llama-conv4', 'llama-conv4-twin', 'llama-conv1', 'llama-conv1-twin'}
    assert {FAMILIES[f'{body}-twin'].input for body in ARCH2_BODIES} == {'learned'}
    assert {FAMILIES[body].input for body in ARCH2_BODIES} == {'static_small'}


def test_the_pilot_grid_runs_each_family_at_its_three_rates() -> None:
    runs = expand(arch2_grid(['cd', 'cd-twin', 'llama-twin']))
    centre = lr_centre(SIZE['S2'])
    rates = {run.name: float(run.flags.split('--learning_rate ')[1].split()[0]) for run in runs}
    names = sorted(name.split('_r')[1].split('_', 1)[1] for name in rates)
    assert names == sorted(
        f'{family}_S2_{label}_s0'
        for family, labels in (
            ('cd', ('x1', 'x2', 'x4')),
            ('cd-twin', ('x0.71', 'x1.41', 'x2.83')),
            ('llama-twin', ('x0.71', 'x1.41', 'x2.83')),
        )
        for label in labels
    )
    for name, rate in rates.items():
        label = name.split('_S2_')[1].split('_')[0]
        assert rate == pytest.approx(centre * ARCH2_RATES[label], rel=1e-3)
    assert all('--max_train_samples 689024 ' in run.flags for run in runs)  # 0.353B
    assert all('arch2/lm_cd_S2.json' in run.flags for run in runs if run.name.split('_')[3].startswith('cd'))


def test_research_train_reads_a_mixer_body_from_a_config_file(train_config: dict, tmp_path: Path) -> None:  # type: ignore[type-arg]
    config = {
        'model_type': 'static_lm',
        'input_embedding': 'static_small',
        'output_embedding': 'learned',
        'text_config': {
            'model_type': 'mixer_body',
            'mixers': ['conv', 'delta'],
            'hidden_size': 32,
            'head_dim': 16,
            'intermediate_size': 32,
            'max_position_embeddings': 8,
        },
    }
    model_file = tmp_path / 'model.json'
    model_file.write_text(json.dumps(config))
    train_config = {key: value for key, value in train_config.items() if key not in ('model_type', 'config_overrides')}
    train_config |= {'config_name': str(model_file), 'max_steps': 60, 'logging_steps': 60, 'custom_lr_scheduler': None}
    flags = [arg for key, value in train_config.items() if value is not None for arg in (f'--{key}', str(value))]
    output_dir = train(parse_arguments(flags))
    model = AutoModelForCausalLM.from_pretrained(output_dir)
    assert isinstance(model.model.text_model, MixerBody)
    # The text is one repeated line of distinct tokens, which a trained model predicts well below chance (ln 40, 3.7).
    blocks = torch.arange(FIRST_WORD_ID, FIRST_WORD_ID + 8)[None]
    assert model(blocks, labels=blocks).loss.item() < 2.0


@pytest.mark.parametrize('kernel', [4, 1])
def test_the_front_convolution_starts_as_the_identity_and_reads_only_earlier_inputs(kernel: int) -> None:
    config = json.loads(
        (Path(__file__).parents[2] / f'research/config/model/arch2/lm_llama_conv{kernel}.json').read_text()
    )
    text_config = config['text_config'] | {
        'hidden_size': 32,
        'num_hidden_layers': 1,
        'num_attention_heads': 2,
        'num_key_value_heads': 2,
        'intermediate_size': 40,
    }
    static = StaticLMConfig(
        vocab_size=V,
        embedding_size=D,
        input_embedding='static_small',
        output_embedding='learned',
        text_config=text_config,
    )
    body = StaticLMForCausalLM(static, torch.randn(V, D)).model.text_model
    assert isinstance(body, LlamaFrontConvModel)
    assert not body.front.weight.any() and body.front.bias is not None and not body.front.bias.any()
    torch.manual_seed(0)
    with torch.no_grad():
        body.front.weight.normal_()
        x = torch.randn(1, 6, 32)
        shifted = x.clone()
        shifted[:, 2] += 1.0
        mixed = body.front(torch.nn.functional.pad(x.transpose(1, 2), (kernel - 1, 0)))
        mixed_shifted = body.front(torch.nn.functional.pad(shifted.transpose(1, 2), (kernel - 1, 0)))
    changed = (mixed - mixed_shifted).abs().sum(1)[0] > 0
    # Position 2's input reaches positions 2 .. 2 + kernel - 1 and no other.
    assert changed.tolist() == [2 <= t < 2 + kernel for t in range(6)]


def test_the_front_convolution_reaches_the_logits_and_keeps_them_causal() -> None:
    config = json.loads((Path(__file__).parents[2] / 'research/config/model/arch2/lm_llama_conv4.json').read_text())
    text_config = config['text_config'] | {
        'hidden_size': 32,
        'num_hidden_layers': 1,
        'num_attention_heads': 2,
        'num_key_value_heads': 2,
        'intermediate_size': 40,
    }
    static = StaticLMConfig(
        vocab_size=V,
        embedding_size=D,
        input_embedding='static_small',
        output_embedding='learned',
        text_config=text_config,
    )
    torch.manual_seed(0)
    model = StaticLMForCausalLM(static, torch.randn(V, D)).eval()
    x = torch.randint(0, V, (2, 9))
    changed = x.clone()
    changed[:, 5:] = (changed[:, 5:] + 1) % V
    with torch.no_grad():
        plain = model(x).logits
        model.model.text_model.front.weight.normal_()
        convolved, later = model(x).logits, model(changed).logits
    assert not torch.allclose(plain, convolved)
    torch.testing.assert_close(convolved[:, :5], later[:, :5], rtol=0, atol=0)


def test_learning_rate_multipliers_address_each_kind_of_mixer() -> None:
    model = _model('cd')
    modules = model.component_modules()
    assert list(modules) == ['input', 'body', 'body.conv', 'body.delta', 'output']
    assert modules['body.delta'] == ('model.text_model.layers.1', 'model.text_model.layers.3')
    components = parameter_components(model, {'body': 0.5, 'body.delta': 2.0})
    by_name = {name: c for name, c in components.items() if name.startswith('model.text_model.')}
    assert {
        c
        for name, c in by_name.items()
        if name.startswith(('model.text_model.layers.1.', 'model.text_model.layers.3.'))
    } == {'body.delta'}
    assert {
        c
        for name, c in by_name.items()
        if not name.startswith(('model.text_model.layers.1.', 'model.text_model.layers.3.'))
    } == {'body'}


def test_an_int8_graphs_check_scores_each_block_as_it_would_be_scored_alone(tmp_path: Path) -> None:
    # Dynamic quantization scales a layer's input over the batch: scored together, a block's CE depends on the others.
    for module in ('onnx', 'onnxruntime', 'onnxscript'):  # the onnx extra
        pytest.importorskip(module)
    sys.path.insert(0, str(Path(__file__).parents[1] / 'tools'))
    from mixer_step_onnx import BLOCK, check, export_step, quantize_output

    model = _model('cd', perturb=0.05)
    step = MixerStep(model).eval()
    export_step(step, tmp_path / 'step.onnx')
    quantize_output(tmp_path / 'step.onnx', tmp_path / 'int8.onnx', model.config.vocab_size)
    blocks = torch.randint(0, V, (3, BLOCK), generator=torch.Generator().manual_seed(0)).numpy()
    blocks[0] = blocks[0] % 3  # a block whose inputs differ in range from the others'

    alone, _ = check(model, step, tmp_path / 'int8.onnx', blocks, alone=True)
    together, _ = check(model, step, tmp_path / 'int8.onnx', blocks)
    each = [check(model, step, tmp_path / 'int8.onnx', block[None])[0] for block in blocks]

    assert alone == pytest.approx(np.mean(each), rel=1e-9)
    assert together != pytest.approx(alone, rel=1e-9)  # the rows of a batch do mix


def test_a_carried_state_is_refused_for_the_research_mixers() -> None:
    model = _model('cd')
    with pytest.raises(ValueError, match="carries the state of rwkv7 mixers only, not of \\['conv', 'delta'"):
        model.model(torch.zeros(1, 3, dtype=torch.long), cache=MixerCache(), use_cache=True)
