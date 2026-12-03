"""The sampler and the block decoder of `staticlm_research.block_sampler`, on PyTorch and on ONNX."""

from pathlib import Path

import numpy as np
import pytest
import torch

from staticlm import StaticLMGenerator, export_onnx_model
from staticlm.backend.onnx import OnnxBackend
from staticlm.models.static_lm.modeling_static_lm import StaticLMForCausalLM
from staticlm_research.block_sampler import (
    Commit,
    OnnxDenoiser,
    TorchDenoiser,
    ar_generate,
    block_generate,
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
    model = save_model(tmp_path, body).eval()
    export_onnx_model(str(tmp_path), scores='chosen')
    return model


CASES = {
    'L4 tau 0.5': (4, Commit(tau=0.5), 8),
    'L2 in 2 calls': (2, Commit(calls=2), 8),
    'L8 in 3 calls': (8, Commit(calls=3), 16),
    'one block with the prompt in it': (32, Commit(tau=0.3), 20),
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
    assert onnx_calls == torch_calls
    assert (torch_tokens[:, :prompt] == prompts).all()


def test_one_token_per_block_and_call_is_next_token_sampling_of_the_denoiser(tmp_path: Path) -> None:
    model = save(tmp_path, 'lfm2')
    prompts = np.random.default_rng(0).integers(5, V, (3, 4))

    tokens, calls = block_generate(
        TorchDenoiser(model, 1), prompts, 6, 1, MASK, Commit(tau=1.0), np.random.default_rng(3)
    )

    # By hand: at each position, a causal forward over the tokens so far and a mask token, scored there.
    rng = np.random.default_rng(3)
    expected = prompts.copy()
    for _ in range(6):
        ids = torch.from_numpy(np.concatenate([expected, np.full((3, 1), MASK)], 1))
        with torch.no_grad():
            logits = model(ids).logits[:, -1].numpy()
        drawn, _ = sample_rows(logits, rng.random(3))
        expected = np.concatenate([expected, drawn[:, None]], 1)
    np.testing.assert_array_equal(tokens, expected)
    assert calls == 6


def test_the_tokens_of_one_call_follow_the_denoiser_distribution(tmp_path: Path) -> None:
    model = save(tmp_path, 'llama')
    draws = 4000
    prompts = np.repeat(np.random.default_rng(0).integers(5, V, (1, 4)), draws, 0)

    tokens, _ = block_generate(TorchDenoiser(model, 2), prompts, 2, 2, MASK, Commit(calls=1), np.random.default_rng(0))

    ids = torch.from_numpy(np.concatenate([prompts[:1], np.full((1, 2), MASK)], 1))
    blocks = torch.arange(6) // 2
    mask = torch.zeros(6, 6).masked_fill_(blocks[None] > blocks[:, None], torch.finfo(torch.float32).min)
    with torch.no_grad():
        p = model(ids, attention_mask=mask[None, None]).logits[0, 4:].softmax(-1).numpy()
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
    save_model(tmp_path, 'lfm2')
    export_onnx_model(str(tmp_path))
    with pytest.raises(ValueError, match="scores='chosen'"):
        OnnxDenoiser(OnnxBackend.from_pretrained(str(tmp_path)), 4)
