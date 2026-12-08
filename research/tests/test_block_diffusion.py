"""The block-diffusion objective of `staticlms_research.block_diffusion` and how `ResearchTrainer` trains with it."""

import itertools
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from staticlms.cli.train import save_final_model
from staticlms.models.static_lm.modeling_static_lm import StaticLMForCausalLM
from staticlms_research.block_diffusion import (
    block_attention,
    block_bound,
    block_diffusion_loss,
    check_body,
    denoiser_hidden,
    weighted_loss,
)
from staticlms_research.train import IDENTITY, build_trainer, run_identity, training_data
from tests.backend.models import BODIES, save_model
from tests.cli.conftest import Parse

MASK = 3
V = 60


def tiny(tmp_path: Path, body: str, monkeypatch: pytest.MonkeyPatch | None = None, **text: Any) -> StaticLMForCausalLM:
    """A tiny saved model of `body`, with the `text` fields changed."""
    if text:
        assert monkeypatch is not None
        monkeypatch.setitem(BODIES, 'other', BODIES[body] | text)
        body = 'other'
    return save_model(tmp_path, body).eval()


def denoiser_logits(model: StaticLMForCausalLM, noisy: torch.Tensor, clean: torch.Tensor, size: int) -> torch.Tensor:
    with torch.no_grad():
        return model.lm_head(denoiser_hidden(model, noisy, clean, size), model.output_table)


def reference_logits(model: StaticLMForCausalLM, noisy: torch.Tensor, clean: torch.Tensor, size: int) -> torch.Tensor:
    """Block by block, as a decoder: transformers' own forward over the clean blocks before and the noisy block, the
    committed blocks attending among themselves both ways, the noisy block to them and to itself."""
    out = []
    for start in range(0, noisy.shape[1], size):
        tokens = torch.cat([clean[:, :start], noisy[:, start : start + size]], dim=1)
        blocks = torch.arange(tokens.shape[1]) // size
        allowed = blocks[None, :] <= blocks[:, None]
        mask = torch.zeros(allowed.shape).masked_fill_(~allowed, torch.finfo(torch.float32).min)
        with torch.no_grad():
            logits = model(tokens, attention_mask=mask.expand(tokens.shape[0], 1, -1, -1)).logits
        out.append(logits[:, start:])
    return torch.cat(out, dim=1)


def noisy_of(clean: torch.Tensor, seed: int = 0) -> torch.Tensor:
    masked = torch.rand(clean.shape, generator=torch.Generator().manual_seed(seed)) < 0.5
    return torch.where(masked, MASK, clean)


CASES = {
    'lfm2 L2': ('lfm2', 2, {}),
    'lfm2 L4': ('lfm2', 4, {}),
    'lfm2 L1': ('lfm2', 1, {}),
    'lfm2 kernel 5, L2': ('lfm2', 2, {'conv_L_cache': 5}),
    'lfm2 with conv bias': ('lfm2', 4, {'conv_bias': True}),
    'lfm2 one block (MDLM)': ('lfm2', 12, {}),
    'llama L4': ('llama', 4, {}),
    'llama one block (MDLM)': ('llama', 12, {}),
}


@pytest.mark.parametrize(('body', 'size', 'text'), CASES.values(), ids=CASES.keys())
def test_the_vectorised_logits_equal_a_block_by_block_decoder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, body: str, size: int, text: dict[str, Any]
) -> None:
    model = tiny(tmp_path, body, monkeypatch, **text)
    clean = torch.randint(5, V, (2, 12), generator=torch.Generator().manual_seed(1))
    noisy = noisy_of(clean)

    torch.testing.assert_close(
        denoiser_logits(model, noisy, clean, size), reference_logits(model, noisy, clean, size), rtol=0, atol=1e-5
    )


@pytest.mark.parametrize('body', ['lfm2', 'llama'])
def test_a_noisy_block_sees_neither_later_blocks_nor_its_own_clean_tokens(tmp_path: Path, body: str) -> None:
    model = tiny(tmp_path, body)
    clean = torch.randint(5, V, (1, 12), generator=torch.Generator().manual_seed(1))
    noisy = torch.where(torch.arange(12) % 4 < 2, MASK, clean)  # the first two of every block masked
    other = clean.clone()
    other[0, 4:6] = 4  # block 1's masked positions in the clean copy
    other[0, 8:] = 4  # every token of block 2
    other_noisy = torch.where(torch.arange(12) % 4 < 2, MASK, other)

    before = denoiser_logits(model, noisy, clean, 4)
    after = denoiser_logits(model, other_noisy, other, 4)

    torch.testing.assert_close(after[:, :8], before[:, :8], rtol=0, atol=0)
    assert not torch.allclose(after[:, 8:], before[:, 8:])


def test_the_masks_follow_bd3_lm() -> None:
    allowed = block_attention(4, 2, clean=True).int()
    # Rows and columns: noisy 0-3, then clean 0-3; blocks {0, 1}, {2, 3}.
    assert allowed.tolist() == [
        [1, 1, 0, 0, 0, 0, 0, 0],
        [1, 1, 0, 0, 0, 0, 0, 0],
        [0, 0, 1, 1, 1, 1, 0, 0],
        [0, 0, 1, 1, 1, 1, 0, 0],
        [0, 0, 0, 0, 1, 1, 0, 0],
        [0, 0, 0, 0, 1, 1, 0, 0],
        [0, 0, 0, 0, 1, 1, 1, 1],
        [0, 0, 0, 0, 1, 1, 1, 1],
    ]


def ar_cross_entropy(model: StaticLMForCausalLM, clean: torch.Tensor, first: int = 0) -> torch.Tensor:
    """Mean over tokens from `first` of -log p(x_i | x_<i) of the one-token block decoder: a causal forward over x_<i
    and a mask token at i, scored at i over every token but the mask token."""
    losses = []
    for i in range(first, clean.shape[1]):
        tokens = torch.cat([clean[:, :i], torch.full((clean.shape[0], 1), MASK)], dim=1)
        with torch.no_grad():
            logits = model(tokens).logits[:, -1]
        logits[:, MASK] = -torch.inf
        losses.append(F.cross_entropy(logits, clean[:, i], reduction='none'))
    return torch.stack(losses).mean()


@pytest.mark.parametrize('body', ['lfm2', 'llama'])
def test_at_one_token_per_block_the_objective_and_the_bound_are_next_token_cross_entropy(
    tmp_path: Path, body: str
) -> None:
    model = tiny(tmp_path, body)
    clean = torch.randint(5, V, (2, 10), generator=torch.Generator().manual_seed(2))
    expected = ar_cross_entropy(model, clean)

    with torch.no_grad():
        # t fixed to 1: every token masked, weight 1.
        loss = block_diffusion_loss(model, clean, 1, MASK, torch.Generator(), rates=(1.0, 1.0))
        bound = block_bound(model, clean, 1, MASK, torch.Generator().manual_seed(5))

    torch.testing.assert_close(loss, expected, rtol=0, atol=1e-5)
    # The bound leaves out the first token, as next-token cross-entropy does.
    torch.testing.assert_close(bound, ar_cross_entropy(model, clean, first=1), rtol=0, atol=1e-5)


def test_the_objective_gives_the_mask_token_no_probability_and_does_not_score_it(tmp_path: Path) -> None:
    model = tiny(tmp_path, 'lfm2')
    clean = torch.randint(5, V, (1, 8), generator=torch.Generator().manual_seed(4))
    clean[0, 2] = MASK  # a mask token in the text itself
    masked = torch.tensor([[False, True, True, True, False, True, False, True]])

    with torch.no_grad():
        total = weighted_loss(model, clean, masked, torch.ones(clean.shape), 4, MASK) * clean.numel()

    logits = denoiser_logits(model, torch.where(masked, MASK, clean), clean, 4)[masked]
    others = torch.arange(logits.shape[-1]) != MASK
    scored = clean[masked] != MASK
    # Every scored token is above MASK, so dropping MASK's column moves its index down by one.
    expected = F.cross_entropy(logits[scored][:, others], clean[masked][scored] - 1, reduction='sum')
    assert total.item() == pytest.approx(expected.item(), abs=1e-5)


def exact_bound_terms(model: StaticLMForCausalLM, clean: torch.Tensor, size: int) -> dict[tuple[int, ...], float]:
    """Per masked subset of the positions after the first of one block (the only block), the summed cross-entropy of
    its masked tokens."""
    terms = {}
    for k in range(1, size):
        for subset in itertools.combinations(range(1, size), k):
            masked = torch.zeros(clean.shape, dtype=torch.bool)
            masked[:, list(subset)] = True
            with torch.no_grad():
                # Weight 1, times the tokens of the batch: the summed cross-entropy.
                total = weighted_loss(model, clean, masked, torch.ones(clean.shape), size, MASK) * clean.numel()
            terms[subset] = total.item()
    return terms


def test_the_bound_estimator_is_unbiased_for_the_u01_nelbo(tmp_path: Path) -> None:
    model = tiny(tmp_path, 'lfm2')
    size = 4
    clean = torch.randint(5, V, (1, size), generator=torch.Generator().manual_seed(3))
    terms = exact_bound_terms(model, clean, size)
    m = size - 1  # the first token is not scored
    # The NELBO under the masking rate t ~ U[0, 1], weight 1 / t: each subset of k of the m masked tokens has
    # probability t^k (1 - t)^(m - k), integrated numerically.
    grid = (np.arange(200_000) + 0.5) / 200_000
    integrand = np.zeros_like(grid)
    for subset, value in terms.items():
        integrand += grid ** len(subset) * (1 - grid) ** (m - len(subset)) / grid * value
    nelbo = float(integrand.mean()) / m
    # The same in closed form: weight (k - 1)! (m - k)! / m! per subset.
    closed = sum(
        math.factorial(len(s) - 1) * math.factorial(m - len(s)) / math.factorial(m) * v for s, v in terms.items()
    )
    assert nelbo == pytest.approx(closed / m, rel=1e-6)

    with torch.no_grad():
        estimate = block_bound(model, clean, size, MASK, torch.Generator().manual_seed(0), draws=4000)

    # Standard error of the mean of 4,000 draws, from the terms' spread: well under 1% here.
    assert estimate.item() == pytest.approx(nelbo, rel=0.03)


@pytest.mark.timeout(300)
def test_the_loss_falls_on_a_toy_corpus(tmp_path: Path) -> None:
    model = tiny(tmp_path, 'lfm2').train()
    # A repeating sequence: each token decides the next.
    corpus = torch.tensor([list(range(5, 17)) * 2] * 8)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    generator = torch.Generator().manual_seed(0)
    losses = []
    for _ in range(150):
        loss = block_diffusion_loss(model, corpus, 4, MASK, generator)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())

    assert np.mean(losses[-20:]) < 0.25 * np.mean(losses[:20])


@pytest.fixture
def lfm2_config(train_config: dict[str, Any], tmp_path: Path) -> dict[str, Any]:
    """`train_config` for a tiny StaticLM of the lfm2 body on blocks of 16 tokens."""
    for key in ('custom_lr_scheduler', 'decay_all_parameters', 'config_overrides'):
        train_config.pop(key)
    config = tmp_path / 'lfm2.json'
    text = BODIES['lfm2'] | {'max_position_embeddings': 16}
    config.write_text(json.dumps({'model_type': 'static_lm', 'input_embedding': 'static_small', 'text_config': text}))
    train_config.update(
        model_type='static_lm',
        config_name=str(config),
        block_size=16,
        max_steps=6,
        eval_strategy='steps',
        eval_steps=3,
    )
    return train_config


def test_a_block_diffusion_run_trains_scores_the_bound_and_records_its_block_size(
    lfm2_config: dict[str, Any], parse: Parse
) -> None:
    trainer = build_trainer(parse(lfm2_config, '--block_diffusion_size', '4'))
    model = trainer.model
    assert isinstance(model, StaticLMForCausalLM)
    start = {name: p.detach().clone() for name, p in model.named_parameters()}

    trainer.train()
    first, second = trainer.evaluate()['eval_loss'], trainer.evaluate()['eval_loss']
    saved = StaticLMForCausalLM.from_pretrained(save_final_model(trainer))

    assert any(not torch.equal(p, start[name]) for name, p in model.named_parameters())
    assert first == second  # the same masks at every evaluation
    # The bound over the evaluation batches in order, one generator seeded once, weighted by rows as the Trainer does.
    generator = torch.Generator().manual_seed(trainer.args.seed)
    total, rows = 0.0, 0
    with torch.no_grad():
        for batch in trainer.get_eval_dataloader():
            ids = batch['input_ids']
            # [MASK] is 4 in the test tokenizer.
            total += block_bound(model.eval(), ids, 4, 4, generator).item() * len(ids)
            rows += len(ids)
    assert first == pytest.approx(total / rows, rel=1e-5)
    assert saved.config.block_diffusion_size == 4 and saved.config.mask_token_id == 4


@pytest.mark.parametrize(
    ('flags', 'message'),
    [
        (('--block_diffusion_size', '0'), 'at least 1'),
        (('--block_diffusion_size', '4', '--block_diffusion_rates', '0.9', '0.2'), 'two numbers'),
        (('--block_diffusion_rates', '0.1', '0.2'), 'needs block_diffusion_size'),
        (('--block_diffusion_size', '4', '--input_mask_rate', '0.1'), 'not run with input_mask_rate'),
        (('--block_diffusion_size', '4', '--downstream_eval_suite', 'training'), 'downstream_eval_suite'),
    ],
)
def test_block_diffusion_refuses_what_it_does_not_run_with(
    lfm2_config: dict[str, Any], parse: Parse, flags: tuple[str, ...], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        parse(lfm2_config, *flags)


def save_start(config: dict[str, Any], parse: Parse, directory: Path, *flags: str) -> StaticLMForCausalLM:
    """A model built by a run of `config` and `flags`, saved in `directory` with that run's record."""
    arguments = parse(config, *flags)
    start = build_trainer(arguments).model
    assert isinstance(start, StaticLMForCausalLM)
    start.save_pretrained(directory)
    (directory / IDENTITY).write_text(json.dumps(run_identity(arguments)))
    return start


def test_a_run_starts_from_the_weights_of_init_from(lfm2_config: dict[str, Any], parse: Parse, tmp_path: Path) -> None:
    text = tmp_path / 'other.txt'
    text.write_text(Path(lfm2_config['train_file']).read_text())
    start = save_start(lfm2_config, parse, tmp_path / 'start', '--train_file', str(text))

    model = build_trainer(parse(lfm2_config, '--seed', '1', '--init_from', str(tmp_path / 'start'))).model

    assert model is not None
    other = build_trainer(parse(lfm2_config, '--seed', '1')).model
    assert other is not None
    for (name, p), q, r in zip(model.state_dict().items(), start.state_dict().values(), other.state_dict().values()):
        assert torch.equal(p, q), name
    assert any(not torch.equal(q, r) for q, r in zip(start.state_dict().values(), other.state_dict().values()))


def test_a_run_refuses_to_read_again_the_data_of_its_start(
    lfm2_config: dict[str, Any], parse: Parse, tmp_path: Path
) -> None:
    save_start(lfm2_config, parse, tmp_path / 'start')
    (tmp_path / 'unrecorded').mkdir()

    with pytest.raises(ValueError, match=r"read again the training data of its start .*\['train.txt'\]"):
        build_trainer(parse(lfm2_config, '--init_from', str(tmp_path / 'start')))
    with pytest.raises(ValueError, match='holds no run_identity.json'):
        build_trainer(parse(lfm2_config, '--init_from', str(tmp_path / 'unrecorded')))


def test_the_data_a_run_read_is_named_alike_in_any_run_root() -> None:
    blocks = {'train_blocks': ['data/token_blocks/fineweb_000', 'data/token_blocks/fineweb_001']}

    assert training_data(blocks) == {'fineweb_000', 'fineweb_001'}
    assert training_data({'train_sources': ['web=a/x.parquet,b/y.parquet']}) == {'x.parquet', 'y.parquet'}
    assert training_data({'dataset_name': 'HuggingFaceFW/fineweb', 'dataset_config_name': 'sample-10BT'}) == {
        'HuggingFaceFW/fineweb:sample-10BT'
    }


def test_the_training_masks_follow_block_diffusion_rates(
    lfm2_config: dict[str, Any], parse: Parse, monkeypatch: pytest.MonkeyPatch
) -> None:
    import staticlms_research.block_diffusion as bd

    seen: list[tuple[float, float]] = []
    draw = bd.draw_masks

    def recording(shape: Any, size: int, rates: tuple[float, float], generator: Any) -> Any:
        seen.append(rates)
        return draw(shape, size, rates, generator)

    monkeypatch.setattr(bd, 'draw_masks', recording)
    trainer = build_trainer(parse(lfm2_config, '--block_diffusion_size', '4', '--block_diffusion_rates', '0.2', '0.6'))
    batch = next(iter(trainer.get_train_dataloader()))
    assert trainer.model is not None

    trainer.compute_loss(trainer.model.train(), dict(batch))

    assert seen == [(0.2, 0.6)]


def test_bf16_training_runs_the_loss_under_autocast(lfm2_config: dict[str, Any], parse: Parse) -> None:
    trainer = build_trainer(parse(lfm2_config, '--block_diffusion_size', '4', '--bf16', 'true'))
    model = trainer.model
    assert isinstance(model, StaticLMForCausalLM)
    dtypes: list[torch.dtype] = []
    model.lm_head.register_forward_hook(lambda module, args, out: dtypes.append(out.dtype))
    batch = next(iter(trainer.get_train_dataloader()))

    trainer.compute_loss(model.train(), dict(batch))
    trainer.compute_loss(model.eval(), dict(batch))

    assert dtypes == [torch.bfloat16, torch.bfloat16]


def test_a_resumed_run_draws_the_masks_of_an_unsplit_run(
    lfm2_config: dict[str, Any], parse: Parse, monkeypatch: pytest.MonkeyPatch
) -> None:
    import staticlms_research.block_diffusion as bd

    seen: list[torch.Tensor] = []
    draw = bd.draw_masks

    def recording(shape: Any, size: int, rates: tuple[float, float], generator: Any) -> Any:
        masked, t = draw(shape, size, rates, generator)
        seen.append(masked)
        return masked, t

    monkeypatch.setattr(bd, 'draw_masks', recording)
    batch = None
    for steps in ((0, 5), (5,)):  # a fresh run reaching step 5, and a job that resumes at step 5
        trainer = build_trainer(parse(lfm2_config, '--block_diffusion_size', '4'))
        assert trainer.model is not None
        batch = batch or dict(next(iter(trainer.get_train_dataloader())))
        for step in steps:
            trainer.state.global_step = step
            trainer.compute_loss(trainer.model.train(), batch)

    fresh_step0, fresh_step5, resumed_step5 = seen
    assert torch.equal(fresh_step5, resumed_step5) and not torch.equal(fresh_step0, fresh_step5)


def test_block_diffusion_refuses_flash_attention_2(tmp_path: Path) -> None:
    model = tiny(tmp_path, 'llama')
    # Set after building, as flash-attn is not installed here; the check reads what the Transformer runs.
    model.model.text_model.config._attn_implementation = 'flash_attention_2'

    with pytest.raises(ValueError, match='attends through a 4D mask'):
        check_body(model)
