"""The sampler and the block decoder of `staticlms_research.block_sampler`, on PyTorch and on ONNX."""

from pathlib import Path
from typing import Any, Literal

import numpy as np
import pytest
import torch

from staticlms import StaticLMGenerator, export_onnx_model
from staticlms.backend.onnx import OnnxBackend
from staticlms.models.static_lm.modeling_static_lm import StaticLMForCausalLM
from staticlms_research.block_sampler import (
    Commit,
    OnnxDenoiser,
    TorchDenoiser,
    ar_generate,
    block_generate,
    max_probability,
    reference_sample_rows,
    sample_rows,
)
from tests.backend.models import save_model

MASK = 3
V = 60


def test_the_sampler_draws_the_reference_inverse_cdf_token() -> None:
    rng = np.random.default_rng(0)
    # The width of the vocabulary, scores of the spread of a trained model's.
    logits = (rng.standard_normal((2000, 29528)) * 3).astype(np.float32)
    uniforms = rng.random(2000)

    tokens, probs = sample_rows(logits, uniforms)

    np.testing.assert_array_equal(tokens, reference_sample_rows(logits, uniforms))
    exact = np.exp(logits.astype(np.float64) - logits.max(1, keepdims=True))
    np.testing.assert_allclose(probs, exact[np.arange(2000), tokens] / exact.sum(1), rtol=1e-12)


@pytest.mark.parametrize(('temperature', 'top_p'), [(1.0, 1.0), (0.7, 1.0), (1.0, 0.8)])
def test_the_sampler_draws_from_the_distribution(temperature: float, top_p: float) -> None:
    logits = np.array([[2.0, 1.0, 0.5, 0.0, -1.0, -3.0]], dtype=np.float32)
    draws = 200_000
    rng = np.random.default_rng(1)

    tokens, _ = sample_rows(np.repeat(logits, draws, 0), rng.random(draws), temperature, top_p)

    p = np.exp(logits[0] / temperature)
    p /= p.sum()
    if top_p < 1:
        order = np.argsort(-p)
        kept = order[: np.searchsorted(np.cumsum(p[order]), top_p) + 1]
        p = np.where(np.isin(np.arange(6), kept), p, 0) / p[kept].sum()
    frequency = np.bincount(tokens, minlength=6) / draws
    # Four standard errors of a frequency of 200,000 draws.
    assert (np.abs(frequency - p) <= 4 * np.sqrt(p * (1 - p) / draws) + 1e-12).all()


def test_the_commit_rule() -> None:
    probs = np.array([0.3, 0.95, 0.5, 0.92])
    assert Commit(tau=0.9).choose(probs, 0).tolist() == [False, True, False, True]
    assert Commit(tau=0.99).choose(probs, 0).tolist() == [False, True, False, False]  # the most confident anyway
    assert Commit(calls=3).choose(probs, 0).tolist() == [False, True, False, True]  # ceil(4 / 3) = 2
    assert Commit(calls=2).choose(probs, 0).tolist() == [False, True, False, True]
    assert Commit(calls=2).choose(probs, 1).tolist() == [True, True, True, True]
    with pytest.raises(ValueError, match='tau or calls'):
        Commit()


def save(tmp_path: Path, body: str) -> StaticLMForCausalLM:
    """A tiny model, exported to a graph that scores chosen positions (the tests that call it need the onnx extra)."""
    for module in ('onnxruntime', 'onnxscript'):
        pytest.importorskip(module)
    model = save_model(tmp_path, body).eval()
    export_onnx_model(str(tmp_path), scores='chosen')
    return model


CASES = {
    'L4 tau 0.5': (4, Commit(tau=0.5), 8),
    'L2 in 2 calls': (2, Commit(calls=2), 8),
    'L8 in 3 calls': (8, Commit(calls=3), 16),
    'one block with the prompt in it': (32, Commit(tau=0.3), 20),
    'L4, confidence by the largest probability': (4, Commit(tau=0.5, by='max'), 8),
}


@pytest.mark.parametrize('body', ['lfm2', 'llama'])
@pytest.mark.parametrize(('size', 'commit', 'prompt'), CASES.values(), ids=CASES.keys())
def test_torch_and_onnx_give_the_same_tokens(
    tmp_path: Path, body: str, size: int, commit: Commit, prompt: int
) -> None:
    model = save(tmp_path, body)
    prompts = np.random.default_rng(0).integers(5, V, (2, prompt))
    backend = OnnxBackend.from_pretrained(str(tmp_path), num_threads=1)

    torch_tokens, torch_calls = block_generate(
        TorchDenoiser(model, size), prompts, 12, size, MASK, commit, np.random.default_rng(7)
    )
    onnx_tokens, onnx_calls = block_generate(
        OnnxDenoiser(backend, size), prompts, 12, size, MASK, commit, np.random.default_rng(7)
    )

    np.testing.assert_array_equal(onnx_tokens, torch_tokens)
    np.testing.assert_array_equal(onnx_calls, torch_calls)
    assert (torch_tokens[:, :prompt] == prompts).all()


def test_one_token_per_block_and_call_is_next_token_sampling_of_the_denoiser(tmp_path: Path) -> None:
    model = save(tmp_path, 'lfm2')
    prompts = np.random.default_rng(0).integers(5, V, (3, 4))

    tokens, calls = block_generate(
        TorchDenoiser(model, 1), prompts, 6, 1, MASK, Commit(tau=1.0), np.random.default_rng(3)
    )

    # By hand: at each position, a causal forward over the tokens so far and a mask token, scored there over every
    # token but the mask token.
    rng = np.random.default_rng(3)
    expected = prompts.copy()
    for _ in range(6):
        ids = torch.from_numpy(np.concatenate([expected, np.full((3, 1), MASK)], 1))
        with torch.no_grad():
            logits = model(ids).logits[:, -1].numpy()
        logits[:, MASK] = -np.inf
        drawn, _ = sample_rows(logits, rng.random(3))
        expected = np.concatenate([expected, drawn[:, None]], 1)
    np.testing.assert_array_equal(tokens, expected)
    assert (calls == 6).all()


def test_the_tokens_of_one_call_follow_the_denoiser_distribution(tmp_path: Path) -> None:
    model = save(tmp_path, 'llama')
    draws = 4000
    prompts = np.repeat(np.random.default_rng(0).integers(5, V, (1, 4)), draws, 0)

    tokens, _ = block_generate(TorchDenoiser(model, 2), prompts, 2, 2, MASK, Commit(calls=1), np.random.default_rng(0))

    ids = torch.from_numpy(np.concatenate([prompts[:1], np.full((1, 2), MASK)], 1))
    blocks = torch.arange(6) // 2
    mask = torch.zeros(6, 6).masked_fill_(blocks[None] > blocks[:, None], torch.finfo(torch.float32).min)
    with torch.no_grad():
        logits = model(ids, attention_mask=mask[None, None]).logits[0, 4:]
    p = logits.index_fill(1, torch.tensor([MASK]), -torch.inf).softmax(-1).numpy()
    for position in range(2):
        frequency = np.bincount(tokens[:, 4 + position], minlength=V) / draws
        sigma = np.sqrt(p[position] * (1 - p[position]) / draws)
        assert (np.abs(frequency - p[position]) <= 5 * sigma + 1e-3).all()


@pytest.mark.parametrize('body', ['lfm2', 'gpt2'])
def test_next_token_sampling_is_the_same_on_torch_and_onnx(tmp_path: Path, body: str) -> None:
    save(tmp_path, body)
    prompts = np.random.default_rng(0).integers(5, V, (2, 5))
    runs = []
    for backend in ('torch', 'onnx'):
        generator = StaticLMGenerator.from_pretrained(str(tmp_path), backend=backend)
        generator.backend.reset()
        runs.append(ar_generate(generator.backend.logits, prompts, 10, np.random.default_rng(4)))

    np.testing.assert_array_equal(runs[0], runs[1])


def test_block_decoding_on_onnx_needs_a_graph_that_scores_chosen_positions(tmp_path: Path) -> None:
    pytest.importorskip('onnxscript')
    save_model(tmp_path, 'lfm2')
    export_onnx_model(str(tmp_path))
    with pytest.raises(ValueError, match="scores='chosen'"):
        OnnxDenoiser(OnnxBackend.from_pretrained(str(tmp_path)), 4)


@pytest.mark.parametrize('top_p', [1.0, 0.7])
def test_the_largest_probability_is_that_of_the_sampled_distribution(top_p: float) -> None:
    logits = np.array([[2.0, 1.0, 0.5, -1.0]], dtype=np.float32)
    p = np.exp(logits[0].astype(np.float64))
    p /= p.sum()
    if top_p < 1:
        p = p[:2] / p[:2].sum()  # the nucleus: 0.61 alone is below 0.7, with 0.22 it reaches it

    assert max_probability(logits, top_p=top_p)[0] == pytest.approx(p.max())
    # The token sampled at u = 0 is the first with weight, and its probability is the same.
    assert sample_rows(logits, np.zeros(1), top_p=top_p)[1][0] == pytest.approx(p.max())


class Fixed:
    """Four masked positions, one confident (0.9 after softmax) and three flat: one committed per call at tau 0.5."""

    scores = np.zeros((4, 6), dtype=np.float32)
    scores[2, 1] = 10.0

    def reset(self) -> None:
        pass

    def __call__(self, tokens: np.ndarray, start: int, end: int, wanted: np.ndarray) -> np.ndarray:
        return self.scores[None, wanted[0]]


def test_by_the_largest_probability_only_committed_positions_are_sampled(monkeypatch: pytest.MonkeyPatch) -> None:
    import staticlms_research.block_sampler as sampler

    sampled: list[int] = []
    real = sampler.draw_rows

    def counting(weights: np.ndarray, *args: Any) -> tuple[np.ndarray, np.ndarray]:
        sampled.append(len(weights))
        return real(weights, *args)

    monkeypatch.setattr(sampler, 'draw_rows', counting)

    tokens, calls = block_generate(
        Fixed(), np.zeros((1, 4), dtype=np.int64), 4, 4, 5, Commit(tau=0.5, by='max'), np.random.default_rng(0)
    )

    assert tokens[0, 6] == 1 and calls.tolist() == [4] and sampled == [1, 1, 1, 1]


@pytest.mark.parametrize('by', ['sample', 'max'])
def test_each_masked_position_s_distribution_is_computed_once_per_call(
    monkeypatch: pytest.MonkeyPatch, by: Literal['sample', 'max']
) -> None:
    import staticlms_research.block_sampler as sampler

    exponentiated: list[int] = []

    class CountingNumpy:
        """numpy, counting the rows of each exp of a 2-d array: the rows whose distribution is computed."""

        def __getattr__(self, name: str) -> Any:
            return getattr(np, name)

        def exp(self, x: np.ndarray) -> np.ndarray:
            if x.ndim == 2:
                exponentiated.append(len(x))
            return np.exp(x)

    monkeypatch.setattr(sampler, 'np', CountingNumpy())

    block_generate(
        Fixed(), np.zeros((1, 4), dtype=np.int64), 4, 4, 5, Commit(tau=0.5, by=by), np.random.default_rng(0)
    )

    # One committed per call: 4, 3, 2 and 1 masked positions.
    assert exponentiated == [4, 3, 2, 1]


@pytest.mark.parametrize('by', ['sample', 'max'])
def test_the_decoder_never_commits_the_mask_token(by: Literal['sample', 'max']) -> None:
    class MaskFirst:
        """Scores the mask token far above every other token: 0.997 of the mass."""

        def reset(self) -> None:
            pass

        def __call__(self, tokens: np.ndarray, start: int, end: int, wanted: np.ndarray) -> np.ndarray:
            scores = np.zeros((*wanted.shape, V), dtype=np.float32)
            scores[..., MASK] = 10.0
            return scores

    tokens, _ = block_generate(
        MaskFirst(), np.full((2, 2), 7), 8, 4, MASK, Commit(calls=1, by=by), np.random.default_rng(0)
    )

    assert (tokens[:, 2:] != MASK).all()


@pytest.mark.parametrize(
    ('temperature', 'top_p'),
    [(0.0, 1.0), (-0.5, 1.0), (float('nan'), 1.0), (1.0, 0.0), (1.0, -0.1), (1.0, 1.1), (1.0, float('nan'))],
)
def test_sampler_rejects_invalid_temperature_and_top_p(temperature: float, top_p: float) -> None:
    logits = np.array([[1.0, 2.0, 3.0]], dtype=np.float32)
    with pytest.raises(ValueError, match='temperature|top_p'):
        sample_rows(logits, np.array([0.5]), temperature=temperature, top_p=top_p)
    with pytest.raises(ValueError, match='temperature|top_p'):
        max_probability(logits, temperature=temperature, top_p=top_p)
