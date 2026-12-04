"""The generation scores and the commands of `staticlm_research.gen_eval`."""

import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch
from transformers import GPT2Config, GPT2LMHeadModel

from staticlm_research.gen_eval import (
    distinct_n,
    document_windows,
    judge_nll,
    main,
    seq_rep_n,
    texts,
    unigram_entropy,
)
from tests.backend.models import save_model
from tests.text_data import save_tokenizer

CLS, SEP, MASK = 2, 3, 4


def test_entropy_and_repetition_against_hand_computed_values() -> None:
    tokens = np.array([[5, 5, 6, 7], [5, 6, 5, 6]])
    # Row 0: frequencies 1/2, 1/4, 1/4; row 1: 1/2, 1/2.
    np.testing.assert_allclose(unigram_entropy(tokens), [1.5 * math.log(2), math.log(2)])
    repeated = np.array([[1, 2, 3, 4, 1, 2, 3, 4, 1]])
    # Six 4-grams, of which four are distinct: (1,2,3,4), (2,3,4,1), (3,4,1,2), (4,1,2,3).
    np.testing.assert_allclose(seq_rep_n(repeated, 4), [1 - 4 / 6])
    np.testing.assert_allclose(distinct_n(repeated, 1), [4 / 9])
    np.testing.assert_allclose(distinct_n(tokens, 2), [1.0, 2 / 3])


def test_a_window_starts_at_a_document_and_holds_no_boundary() -> None:
    blocks = np.array(
        [
            [CLS, 5, 6, SEP, CLS, 7, 8, 9, 10, 11],  # the first document is too short; the second fits
            [5, 6, 7, 8, 9, 10, 11, 12, 13, 14],  # no document start
            [9, CLS, 5, 6, SEP, 8, 9, 7, 1, 1],  # the boundary is inside
        ]
    )

    windows = document_windows(blocks, CLS, {SEP}, 5)

    np.testing.assert_array_equal(windows, [[CLS, 7, 8, 9, 10]])


def test_the_judge_nll_is_the_forward_over_prompt_and_continuation(tmp_path: Path) -> None:
    tokenizer = save_tokenizer(tmp_path, 40)
    torch.manual_seed(0)
    judge = GPT2LMHeadModel(GPT2Config(vocab_size=40, n_embd=16, n_layer=1, n_head=2)).eval()

    nll = judge_nll(judge, tokenizer, ['w1 w2'], ['w3 w4 w5'])

    # The judge's tokenizer adds [CLS] ... [SEP] around each text: prompt [CLS] w1 w2 [SEP], continuation the same.
    ids = torch.tensor([[2, 6, 7, 3, 2, 8, 9, 10, 3]])
    with torch.no_grad():
        logits = judge(ids).logits[0]
    expected = torch.nn.functional.cross_entropy(logits[3:-1], ids[0, 4:]).item()
    assert nll[0] == pytest.approx(expected, rel=1e-6)


def test_the_continuation_text_is_what_the_row_adds_after_its_prompt(tmp_path: Path) -> None:
    tokenizer = save_tokenizer(tmp_path, 40)
    prompts, continuations = texts(tokenizer, np.array([[CLS, 6, 7, 8, 9]]), 3)
    assert prompts == ['w1 w2'] and continuations == [' w3 w4']


@pytest.mark.parametrize('block', [None, 4])
def test_sampling_and_scoring_end_to_end(
    tmp_path: Path, block: int | None, capsys: pytest.CaptureFixture[str]
) -> None:
    model = save_model(tmp_path / 'model', 'lfm2')
    if block is not None:
        model.config.block_diffusion_size, model.config.mask_token_id = block, MASK
        model.save_pretrained(tmp_path / 'model')
    save_tokenizer(tmp_path / 'model', 60)
    references = np.random.default_rng(0).integers(5, 60, (6, 16))
    references[:, 0] = CLS
    np.savez(tmp_path / 'prompts.npz', prompts=references[:, :8], references=references, prompt=8, new=8)

    flags = ['--calls', '2', '--by', 'max'] if block else []
    main(
        [
            'sample',
            str(tmp_path / 'model'),
            '--prompts',
            str(tmp_path / 'prompts.npz'),
            '--out',
            str(tmp_path / 's.npz'),
            '--batch',
            '4',
            *flags,
        ]
    )
    main(['score', str(tmp_path / 's.npz'), str(tmp_path / 'model'), '--family_judge', str(tmp_path / 'model')])

    out = json.loads(capsys.readouterr().out)
    samples = np.load(tmp_path / 's.npz')['tokens']
    assert samples.shape == (6, 16) and (samples[:, :8] == references[:, :8]).all()
    assert out['setting']['block_diffusion_size'] == block
    # The rows of a batch draw from one stream in turn, so the draws of a row depend on the batch.
    assert out['setting']['batch'] == 4
    # Per sample: one call per token next-token; 2 blocks x 2 calls for 8 tokens with block diffusion.
    assert out['setting']['calls_per_token'] == (0.5 if block else 1.0)
    assert out['reference']['entropy']['mean'] == pytest.approx(unigram_entropy(references[:, 8:]).mean())
    assert len(out['sample']['family_nll']['values']) == 6


def test_sampling_refuses_a_length_other_than_the_references(tmp_path: Path) -> None:
    save_model(tmp_path / 'model', 'lfm2')
    references = np.random.default_rng(0).integers(5, 60, (2, 16))
    np.savez(tmp_path / 'prompts.npz', prompts=references[:, :8], references=references, prompt=8, new=8)

    with pytest.raises(SystemExit, match='--new_tokens 4, but the references of prompts.npz continue for 8'):
        main(
            [
                'sample',
                str(tmp_path / 'model'),
                '--prompts',
                str(tmp_path / 'prompts.npz'),
                '--out',
                str(tmp_path / 's.npz'),
                '--new_tokens',
                '4',
            ]
        )
    assert not (tmp_path / 's.npz').exists()
