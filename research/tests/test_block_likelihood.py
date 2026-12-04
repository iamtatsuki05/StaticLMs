"""The test bound and the continuation bound of `staticlm_research.block_likelihood`."""

import itertools
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from staticlm.models.static_lm.modeling_static_lm import StaticLMForCausalLM
from staticlm_research.block_diffusion import weighted_loss
from staticlm_research.block_likelihood import blocks_bound, continuation_nll, harness_class, recorded
from tests.backend.models import save_model
from tests.text_data import save_tokenizer

MASK = 4


def block_model(tmp_path: Path, size: int) -> StaticLMForCausalLM:
    model = save_model(tmp_path, 'lfm2').eval()
    model.config.block_diffusion_size, model.config.mask_token_id = size, MASK
    return model


def next_token_nll(model: StaticLMForCausalLM, tokens: list[int]) -> list[float]:
    """-log p(x_i | x_<i) of the one-token block decoder at every position: a forward over x_<i and a mask token,
    over every token but the mask token."""
    out = []
    for i in range(len(tokens)):
        with torch.no_grad():
            logits = model(torch.tensor([tokens[:i] + [MASK]])).logits[0, -1]
        logits[MASK] = -torch.inf
        out.append(F.cross_entropy(logits, torch.tensor(tokens[i])).item())
    return out


def test_at_one_token_per_block_the_test_bound_is_the_next_token_cross_entropy(tmp_path: Path) -> None:
    model = block_model(tmp_path, 1)
    blocks = np.random.default_rng(0).integers(5, 60, (3, 8))

    bound = blocks_bound(model, blocks, draws=2)

    np.testing.assert_allclose(bound, [np.mean(next_token_nll(model, row.tolist())[1:]) for row in blocks], atol=1e-5)


def test_at_one_token_per_block_the_continuation_bound_is_its_cross_entropy(tmp_path: Path) -> None:
    model = block_model(tmp_path, 1)
    context, continuation = [2, 7, 8], [9, 10, 11]

    nll = continuation_nll(model, context, continuation, 2, torch.Generator())

    assert nll == pytest.approx(sum(next_token_nll(model, context + continuation)[3:]), abs=1e-4)


def test_the_continuation_bound_is_unbiased_and_never_masks_the_context(tmp_path: Path) -> None:
    model = block_model(tmp_path, 4)
    context, continuation = [2, 7], [9, 10]
    ids = torch.tensor([context + continuation])
    # Exact: every nonempty subset S of the two continuation positions, weight (k - 1)! (m - k)! / m!.
    exact = 0.0
    for k in (1, 2):
        for subset in itertools.combinations((2, 3), k):
            masked = torch.zeros(1, 4, dtype=torch.bool)
            masked[0, list(subset)] = True
            with torch.no_grad():
                total = weighted_loss(model, ids, masked, torch.ones(1, 4), 4, MASK).item() * 4
            exact += math.factorial(k - 1) * math.factorial(2 - k) / math.factorial(2) * total

    estimate = continuation_nll(model, context, continuation, 4000, torch.Generator().manual_seed(0))

    assert estimate == pytest.approx(exact, rel=0.03)


def test_a_model_without_a_recorded_block_size_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match='not a block-diffusion model'):
        recorded(save_model(tmp_path, 'lfm2'))


def test_the_harness_returns_minus_the_continuation_bound(tmp_path: Path) -> None:
    pytest.importorskip('lm_eval')
    model = block_model(tmp_path, 1)
    tokenizer = save_tokenizer(tmp_path, 60)
    harness = harness_class()(model, tokenizer, draws=2)
    request = SimpleNamespace(args=('w2 w3', ' w4 w5'))

    ((loglikelihood, greedy),) = harness.loglikelihood([request])

    # [CLS] opens the context; words w2... are ids 7...
    expected = sum(next_token_nll(model, [2, 7, 8, 9, 10])[3:])
    assert loglikelihood == pytest.approx(-expected, abs=1e-4) and greedy is False


def test_the_harness_keeps_no_context_when_the_continuation_fills_the_trained_length(tmp_path: Path) -> None:
    pytest.importorskip('lm_eval')
    model = block_model(tmp_path, 1)
    harness = harness_class()(model, save_tokenizer(tmp_path, 60), draws=2)
    harness._max_length = 2

    ((loglikelihood, _),) = harness.loglikelihood([SimpleNamespace(args=('w2 w3', ' w4 w5'))])

    assert loglikelihood == pytest.approx(-sum(next_token_nll(model, [9, 10])), abs=1e-4)


def test_the_harness_refuses_a_continuation_longer_than_the_trained_length(tmp_path: Path) -> None:
    pytest.importorskip('lm_eval')
    harness = harness_class()(block_model(tmp_path, 1), save_tokenizer(tmp_path, 60), draws=2)
    harness._max_length = 1

    with pytest.raises(ValueError, match='longer than the 1 positions'):
        harness.loglikelihood([SimpleNamespace(args=('w2 w3', ' w4 w5'))])
