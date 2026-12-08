"""Draft-and-verify decoding of `staticlms_research.spec_heads`: a draft model on PyTorch and ONNX, and trained heads."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from staticlms import export_onnx_model
from staticlms.backend.onnx import OnnxBackend
from staticlms.models.static_lm.modeling_static_lm import StaticLMForCausalLM
from staticlms_research.spec_heads import (
    OnnxScorer,
    Scorer,
    SpecHeads,
    TorchScorer,
    draft_generate,
    draw,
    head_loss,
    heads_generate,
    main,
    softmax64,
    train_heads,
    verify,
)
from tests.backend.models import V, save_model

PROMPT = np.array([7, 12, 9, 30, 21])


def save(directory: Path, body: str) -> tuple[StaticLMForCausalLM, OnnxBackend]:
    """A tiny model and its chosen-position graph (the tests that call it need the onnx extra)."""
    for module in ('onnxruntime', 'onnxscript'):
        pytest.importorskip(module)
    model = save_model(directory, body).eval()
    export_onnx_model(str(directory), scores='chosen')
    return model, OnnxBackend.from_pretrained(str(directory), num_threads=1)


@torch.no_grad()
def ar_greedy(model: StaticLMForCausalLM, prompt: np.ndarray, new_tokens: int) -> np.ndarray:
    ids = torch.from_numpy(prompt)[None]
    for _ in range(new_tokens):
        ids = torch.cat([ids, model(ids).logits[:, -1].argmax(-1, keepdim=True)], dim=1)
    return ids[0].numpy()


def test_greedy_verification_counts_the_accepted_prefix() -> None:
    scores = np.eye(5)[[0, 1, 4, 2]] * 5  # the target's argmax at the four positions: 0, 1, 4, 2
    nothing = np.zeros(3)

    assert verify(scores, np.array([0, 1, 4]), None, nothing, 0.0) == [0, 1, 4, 2]  # all accepted, and the bonus
    assert verify(scores, np.array([0, 3, 4]), None, nothing, 0.0) == [0, 1]  # one accepted, then the target's token
    assert verify(scores, np.array([2, 1, 4]), None, nothing, 0.0) == [0]  # none accepted


def test_sampling_verification_by_hand() -> None:
    p, q = np.array([0.4, 0.4, 0.2]), np.array([0.8, 0.1, 0.1])
    scores = np.log(np.stack([p, p]))
    drafts, draft_probs = np.array([0]), q[None]

    # p(0) / q(0) = 0.5: accepted at u = 0.4, and the bonus token is drawn from p.
    assert verify(scores, drafts, draft_probs, np.array([0.4]), 0.5) == [0, 1]
    # Rejected at u = 0.6; the residual max(0, p - q) = (0, 0.3, 0.1) is normalised to (0, 0.75, 0.25).
    assert verify(scores, drafts, draft_probs, np.array([0.6]), 0.5) == [1]
    assert verify(scores, drafts, draft_probs, np.array([0.6]), 0.9) == [2]


def test_the_first_token_of_speculative_sampling_has_the_target_distribution() -> None:
    p = softmax64(np.array([[1.0, 0.0, -1.0, 0.5]]))[0]
    q = softmax64(np.array([[-0.5, 1.0, 0.2, 0.0]]))[0]  # a draft that disagrees
    draws, rng = 40_000, np.random.default_rng(0)
    first = np.empty(draws, dtype=np.int64)
    for i in range(draws):
        u = rng.random(3)
        x = draw(q, u[0])
        first[i] = verify(np.log(np.stack([p, p])), np.array([x]), q[None], u[1:2], u[2])[0]

    frequency = np.bincount(first, minlength=4) / draws
    assert (np.abs(frequency - p) <= 5 * np.sqrt(p * (1 - p) / draws)).all()


@pytest.mark.parametrize('gamma', [1, 3])
def test_draft_model_greedy_equals_next_token_greedy_on_torch_and_onnx(tmp_path: Path, gamma: int) -> None:
    target, target_onnx = save(tmp_path / 'target', 'lfm2')
    draft, draft_onnx = save(tmp_path / 'draft', 'llama')  # another body: different weights, so some drafts fail
    expected = ar_greedy(target, PROMPT, 24)
    runs = []
    pairs: list[tuple[Scorer, Scorer]] = [
        (TorchScorer(target), TorchScorer(draft)),
        (OnnxScorer(target_onnx), OnnxScorer(draft_onnx)),
    ]
    for target_scorer, draft_scorer in pairs:
        tokens, accepted = draft_generate(
            target_scorer, draft_scorer, PROMPT, 24, gamma, np.random.default_rng(0), greedy=True
        )
        np.testing.assert_array_equal(tokens, expected)
        runs.append(accepted)
    assert runs[0] == runs[1]


@pytest.mark.parametrize('greedy', [True, False])
def test_a_draft_identical_to_the_target_accepts_everything(tmp_path: Path, greedy: bool) -> None:
    model, _ = save(tmp_path, 'lfm2')

    tokens, accepted = draft_generate(
        TorchScorer(model), TorchScorer(model), PROMPT, 20, 4, np.random.default_rng(1), greedy=greedy
    )

    assert accepted == [4] * 4  # (4 + 1) tokens a round: 20 tokens in 4 rounds
    if greedy:
        np.testing.assert_array_equal(tokens, ar_greedy(model, PROMPT, 20))


def test_speculative_sampling_gives_the_same_tokens_on_torch_and_onnx(tmp_path: Path) -> None:
    target, target_onnx = save(tmp_path / 'target', 'lfm2')
    draft, draft_onnx = save(tmp_path / 'draft', 'llama')

    torch_run = draft_generate(TorchScorer(target), TorchScorer(draft), PROMPT, 20, 3, np.random.default_rng(5))
    onnx_run = draft_generate(OnnxScorer(target_onnx), OnnxScorer(draft_onnx), PROMPT, 20, 3, np.random.default_rng(5))

    np.testing.assert_array_equal(onnx_run[0], torch_run[0])
    assert onnx_run[1] == torch_run[1]


def test_onnx_draft_and_verify_needs_a_graph_that_scores_chosen_positions(tmp_path: Path) -> None:
    pytest.importorskip('onnxscript')
    save_model(tmp_path, 'lfm2')
    export_onnx_model(str(tmp_path))
    with pytest.raises(ValueError, match="scores='chosen'"):
        OnnxScorer(OnnxBackend.from_pretrained(str(tmp_path)))


def toy_batches() -> list[torch.Tensor]:
    """A repeating pattern of period 7: the next tokens are a function of the current one."""
    pattern = torch.arange(10, 17)
    return [pattern.repeat(3)[offset : offset + 16][None].repeat(4, 1) for offset in range(7)]


@pytest.fixture(scope='module')
def trained(tmp_path_factory: pytest.TempPathFactory) -> tuple[StaticLMForCausalLM, SpecHeads, list[float], dict]:
    model = save_model(tmp_path_factory.mktemp('trunk'), 'llama')
    # Heads draft what a trunk that has learnt the data predicts, so the trunk learns the pattern first.
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    for step in range(100):
        batch = toy_batches()[step % 7]
        optimizer.zero_grad()
        model(batch, labels=batch).loss.backward()
        optimizer.step()
    model.eval()
    for p in model.parameters():
        p.grad = None
    before = {name: tensor.clone() for name, tensor in model.state_dict().items()}
    torch.manual_seed(0)
    heads = SpecHeads(model, 3)
    return model, heads, train_heads(model, heads, toy_batches(), 150, 1e-2), before


def test_head_training_leaves_the_trunk_alone(trained: tuple) -> None:
    model, heads, _, before = trained

    after = model.state_dict()
    assert after.keys() == before.keys()
    assert all(torch.equal(after[name], before[name]) for name in before)
    assert all(p.grad is None for p in model.parameters())
    assert all(p.grad is not None for p in heads.parameters())
    assert not any(name.startswith('heads') for name in after)


def test_head_loss_falls_on_a_repeating_corpus(trained: tuple) -> None:
    model, heads, losses, _ = trained

    assert losses[0] > 3.5  # about log V = 4.1 at the start
    assert np.mean(losses[-10:]) < 0.5 * losses[0]
    assert head_loss(model, heads, toy_batches()[0]) < 0.5 * losses[0]


def test_heads_greedy_equals_next_token_greedy(trained: tuple) -> None:
    model, heads, _, _ = trained
    prompt = np.array([10, 11, 12, 13])

    tokens, accepted = heads_generate(model, heads, prompt, 21, np.random.default_rng(0), greedy=True)

    np.testing.assert_array_equal(tokens, ar_greedy(model, prompt, 21))
    assert sum(accepted) > 0  # trained heads draft the pattern

    untrained = SpecHeads(model, 2)
    other, accepted = heads_generate(model, untrained, PROMPT, 12, np.random.default_rng(0), greedy=True)
    np.testing.assert_array_equal(other, ar_greedy(model, PROMPT, 12))  # lossless however bad the drafts are


def test_heads_sampling_accepts_the_trained_pattern(trained: tuple) -> None:
    model, heads, _, _ = trained

    tokens, accepted = heads_generate(model, heads, np.array([10, 11, 12, 13]), 30, np.random.default_rng(2), k=2)

    assert len(tokens) == 34
    assert np.mean(accepted) > 0.5
    assert tokens.max() < V


def test_the_draft_command_reports_acceptance(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    save_model(tmp_path / 'target', 'lfm2')
    save_model(tmp_path / 'draft', 'llama')
    np.savez(tmp_path / 'prompts.npz', prompts=np.tile(PROMPT, (2, 1)))

    main(['draft', str(tmp_path / 'target'), str(tmp_path / 'target'), '--prompts', str(tmp_path / 'prompts.npz'),
          '--new_tokens', '6', '--gamma', '2', '--greedy'])  # fmt: skip
    main(['draft', str(tmp_path / 'target'), str(tmp_path / 'draft'), '--prompts', str(tmp_path / 'prompts.npz'),
          '--new_tokens', '6', '--gamma', '2'])  # fmt: skip

    same, other = (json.loads(line) for line in capsys.readouterr().out.splitlines())
    # The target drafting for itself accepts every draft: 3 tokens per call, 2 rounds of 6 tokens per prompt.
    assert same['draft_acceptance'] == 1.0 and same['tokens_per_call'] == 3.0 and same['rounds'] == 4
    assert 0 <= other['draft_acceptance'] <= 1 and other['prompts'] == 2


class TableScorer:
    """Scores the next token from the last two tokens through a fixed table: a second-order chain."""

    def __init__(self, table: np.ndarray) -> None:
        self.table = table

    def reset(self) -> None:
        pass

    def __call__(self, tokens: np.ndarray, confirmed: int, count: int) -> np.ndarray:
        rows = [self.table[tokens[i - 1], tokens[i]] for i in range(len(tokens) - count, len(tokens))]
        return np.array(rows, dtype=np.float32)


@pytest.mark.parametrize('gamma', [2, 3])
def test_the_joint_distribution_of_several_tokens_is_the_targets(gamma: int) -> None:
    vocab, new = 3, 3
    tables = np.random.default_rng(123).normal(size=(2, vocab, vocab, vocab)) * 1.5
    target, draft = TableScorer(tables[0]), TableScorer(tables[1])
    prompt = np.array([0, 1])
    exact = {}
    for continuation in np.ndindex(*(vocab,) * new):
        seq, p = [0, 1], 1.0
        for token in continuation:
            p *= softmax64(tables[0][seq[-2], seq[-1]].astype(np.float32)[None])[0][token]
            seq.append(token)
        exact[continuation] = p
    runs, rng = 20_000, np.random.default_rng(0)
    counts = dict.fromkeys(exact, 0)
    for _ in range(runs):
        tokens, _ = draft_generate(target, draft, prompt, new, gamma, rng)
        counts[tuple(int(t) for t in tokens[2:])] += 1

    chi2 = sum((counts[k] - runs * p) ** 2 / (runs * p) for k, p in exact.items())
    # 26 degrees of freedom: the 0.999 quantile is about 54. Reusing a draft's uniform to accept it, or one draft
    # row's probabilities for every draft, gives thousands.
    assert chi2 < 60


def test_an_onnx_scorer_serves_one_prompt_after_another(tmp_path: Path) -> None:
    target, target_onnx = save(tmp_path / 'target', 'lfm2')
    _, draft_onnx = save(tmp_path / 'draft', 'llama')
    scorers = OnnxScorer(target_onnx), OnnxScorer(draft_onnx)
    for prompt in (PROMPT, np.concatenate([PROMPT, PROMPT, PROMPT])):
        tokens, _ = draft_generate(*scorers, prompt, 12, 2, np.random.default_rng(0), greedy=True)
        np.testing.assert_array_equal(tokens, ar_greedy(target, prompt, 12))


def test_spec_heads_support_gpt2_config_and_guard_short_blocks_and_invalid_k(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from staticlms.models.static_lm.modeling_static_lm import INPUT_EMBEDDINGS, StaticLMConfig
    from staticlms_research.input_variants import INPUT_VARIANTS

    gpt2_model = save_model(tmp_path / 'gpt2', 'gpt2').eval()
    heads = SpecHeads(gpt2_model, 2)
    assert len(heads.heads) == 2

    with pytest.raises(ValueError, match='needs sequence length T > 3'):
        head_loss(gpt2_model, heads, torch.ones((1, 3), dtype=torch.long))
    with pytest.raises(ValueError, match='heads_generate needs 1 <= k <= 2'):
        heads_generate(gpt2_model, heads, PROMPT, 4, np.random.default_rng(0), k=0)

    monkeypatch.setitem(INPUT_EMBEDDINGS, 'static_small16', INPUT_VARIANTS['static_small16'])
    cfg = StaticLMConfig.from_dict(gpt2_model.config.to_dict())
    cfg.input_embedding = 'static_small16'
    StaticLMForCausalLM(cfg, torch.randn(cfg.vocab_size, cfg.embedding_size)).save_pretrained(tmp_path / 'variant')
    monkeypatch.delitem(INPUT_EMBEDDINGS, 'static_small16')
    np.savez(tmp_path / 'prompts.npz', prompts=PROMPT[None])
    main(
        [
            'draft',
            str(tmp_path / 'variant'),
            str(tmp_path / 'variant'),
            '--prompts',
            str(tmp_path / 'prompts.npz'),
            '--new_tokens',
            '2',
            '--gamma',
            '1',
            '--greedy',
        ]
    )
    assert json.loads(capsys.readouterr().out)['draft_acceptance'] == 1.0
