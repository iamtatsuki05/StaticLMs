"""The test bound and the continuation bound of `staticlms_research.block_likelihood`."""

import itertools
import json
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from datasets import Dataset

from staticlms.models.static_lm.modeling_static_lm import INPUT_EMBEDDINGS, StaticLMConfig, StaticLMForCausalLM
from staticlms_research.block_diffusion import weighted_loss
from staticlms_research.block_likelihood import (
    block_diffusion_spec,
    blocks_bound,
    continuation_nll,
    harness_class,
    is_greedy,
    main,
    slice_blocks,
)
from staticlms_research.input_variants import INPUT_VARIANTS
from tests.backend.models import save_model
from tests.text_data import FIRST_WORD_ID, save_tokenizer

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
        block_diffusion_spec(save_model(tmp_path, 'lfm2'))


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


def greedy_tokens(model: StaticLMForCausalLM, context: list[int], count: int) -> list[int]:
    """`count` tokens of next-token greedy decoding by the one-token block decoder, never the mask token."""
    tokens = list(context)
    for _ in range(count):
        with torch.no_grad():
            logits = model(torch.tensor([tokens + [MASK]])).logits[0, -1]
        logits[MASK] = -torch.inf
        tokens.append(int(logits.argmax()))
    return tokens[len(context) :]


def test_the_harness_says_whether_the_continuation_is_the_greedy_one(tmp_path: Path) -> None:
    pytest.importorskip('lm_eval')
    model = block_model(tmp_path, 1)
    harness = harness_class()(model, save_tokenizer(tmp_path, 60), draws=2)
    greedy = greedy_tokens(model, [2, 7, 8], 3)
    assert min(greedy) >= FIRST_WORD_ID  # words, which a text gives
    other = [*greedy[:2], FIRST_WORD_ID + (greedy[2] - FIRST_WORD_ID + 1) % 50]

    def text(tokens: list[int]) -> str:
        return ''.join(f' w{token - FIRST_WORD_ID}' for token in tokens)

    results = harness.loglikelihood([SimpleNamespace(args=('w2 w3', text(t))) for t in (greedy, other)])

    assert [is_greedy for _, is_greedy in results] == [True, False]


def test_the_harness_keeps_no_context_when_the_continuation_fills_the_trained_length(tmp_path: Path) -> None:
    pytest.importorskip('lm_eval')
    model = block_model(tmp_path, 1)
    harness = harness_class()(model, save_tokenizer(tmp_path, 60), draws=2)
    harness._max_length = 2

    ((loglikelihood, _),) = harness.loglikelihood([SimpleNamespace(args=('w2 w3', ' w4 w5'))])

    assert loglikelihood == pytest.approx(-sum(next_token_nll(model, [9, 10])), abs=1e-4)
    assert harness.pairs == 1 and harness.truncated == 1

    ((empty_ll, _),) = harness.loglikelihood([SimpleNamespace(args=('', 'w4'))])
    assert empty_ll == pytest.approx(-next_token_nll(model, [2, 9])[1], abs=1e-4)
    assert harness.pairs == 2 and harness.truncated == 1


def test_the_harness_refuses_a_continuation_longer_than_the_trained_length(tmp_path: Path) -> None:
    pytest.importorskip('lm_eval')
    harness = harness_class()(block_model(tmp_path, 1), save_tokenizer(tmp_path, 60), draws=2)
    harness._max_length = 1

    with pytest.raises(ValueError, match='longer than the 1 positions'):
        harness.loglikelihood([SimpleNamespace(args=('w2 w3', ' w4 w5'))])


def test_slice_blocks_and_main_validate_bounds_and_register_input_variants(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    dataset = Dataset.from_dict({'input_ids': [[5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16]]})
    dataset.save_to_disk(tmp_path / 'blocks')
    for start, count in ((-10, 2), (2, 2), (0, 0), (3, None)):
        with pytest.raises(ValueError, match='out of range'):
            slice_blocks(dataset, start, count)

    monkeypatch.setitem(INPUT_EMBEDDINGS, 'static_small16', INPUT_VARIANTS['static_small16'])
    base = block_model(tmp_path / 'base', 2)
    cfg = StaticLMConfig.from_dict(base.config.to_dict())
    cfg.input_embedding = 'static_small16'
    cfg.block_diffusion_size, cfg.mask_token_id = 2, MASK
    StaticLMForCausalLM(cfg, torch.randn(cfg.vocab_size, cfg.embedding_size)).save_pretrained(tmp_path / 'variant_bd')
    monkeypatch.delitem(INPUT_EMBEDDINGS, 'static_small16')

    with pytest.raises(ValueError, match='out of range'):
        main(['bound', str(tmp_path / 'variant_bd'), str(tmp_path / 'blocks'), '--start', '-10', '--count', '2'])

    main(
        [
            'bound',
            str(tmp_path / 'variant_bd'),
            str(tmp_path / 'blocks'),
            '--start',
            '-2',
            '--count',
            '2',
            '--draws',
            '2',
        ]
    )
    parsed = json.loads(capsys.readouterr().out)
    assert parsed['blocks'] == 2 and math.isfinite(parsed['nats_per_token'])


def test_is_greedy_pads_partial_tail_blocks_with_mask_tokens(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    model = block_model(tmp_path, 4)
    seen_lengths: list[int] = []
    original_forward = model.forward

    def spy_forward(input_ids: torch.Tensor, **kwargs: Any) -> Any:
        seen_lengths.append(int(input_ids.shape[1]))
        assert int(input_ids[0, -1]) == MASK
        return original_forward(input_ids=input_ids, **kwargs)

    monkeypatch.setattr(model, 'forward', spy_forward)
    with torch.no_grad():
        logits = original_forward(torch.tensor([[2, 7, MASK, MASK]])).logits
    assert logits is not None
    padded_scores = logits[0, 2].clone()
    padded_scores[MASK] = -torch.inf
    greedy_token = int(padded_scores.argmax())

    assert is_greedy(model, [2, 7], [greedy_token]) is True
    assert seen_lengths == [4]
