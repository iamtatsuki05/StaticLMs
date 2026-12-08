"""`StaticLMGenerator` on the `torch` backend and on a registered one, and what it needs without the onnx extra."""

import itertools
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, ClassVar, Self, cast

import numpy as np
import pytest
import torch
from transformers import GenerationConfig
from transformers.generation.logits_process import TemperatureLogitsWarper, TopKLogitsWarper, TopPLogitsWarper

from staticlms import GENERATION_BACKENDS, StaticLMGenerator
from staticlms.generator import (
    UNSUPPORTED_GENERATION_SETTINGS,
    TorchBackend,
    _drawn,
    _float32_probabilities,
    _sample,
)
from tests.backend.models import BODIES, MAX_POSITIONS, V, prompt, save_model


@pytest.mark.parametrize('body', sorted(BODIES))
def test_torch_backend_returns_what_generate_returns(tmp_path: Path, body: str) -> None:
    model = save_model(tmp_path, body)
    ids = prompt()
    expected = model.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=40, do_sample=False)

    out = StaticLMGenerator.from_pretrained(str(tmp_path)).generate(ids, max_new_tokens=40)

    assert out.dtype == np.int64
    np.testing.assert_array_equal(out, expected.numpy())


def test_the_torch_backend_scores_the_last_position_of_a_prompt_alone(tmp_path: Path) -> None:
    model = save_model(tmp_path)
    scored: list[int] = []
    model.lm_head.register_forward_hook(lambda module, args, out: scored.append(args[0].shape[1]))
    ids = prompt(length=9).numpy()

    scores = TorchBackend(model).logits(ids, np.broadcast_to(np.arange(9), ids.shape).copy())

    assert scored == [1]
    with torch.inference_mode():
        expected = model(torch.from_numpy(ids)).logits[:, -1].numpy()
    np.testing.assert_allclose(scores, expected, rtol=1e-5, atol=1e-6)


def test_a_row_that_ends_is_padded_as_generate_pads_it(tmp_path: Path) -> None:
    model = save_model(tmp_path)
    ids = prompt()
    free = StaticLMGenerator.from_pretrained(str(tmp_path)).generate(ids, max_new_tokens=20)
    # The fourth new token of the first row ends it; the second row goes on unless it emits that token too.
    eos = int(free[0, ids.shape[1] + 3])
    expected = model.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=20, eos_token_id=eos)

    out = StaticLMGenerator.from_pretrained(str(tmp_path)).generate(ids, max_new_tokens=20, eos_token_id=eos)

    np.testing.assert_array_equal(out, expected.numpy())


def test_ended_rows_take_the_pad_token_and_any_of_several_end_tokens_ends_a_row(tmp_path: Path) -> None:
    model = save_model(tmp_path, pad_token_id=7)
    ids = prompt(batch=3)
    free = StaticLMGenerator.from_pretrained(str(tmp_path)).generate(ids, max_new_tokens=20)
    eos = [int(free[0, ids.shape[1] + 3]), int(free[1, ids.shape[1] + 6])]
    expected = model.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=20, eos_token_id=eos)

    out = StaticLMGenerator.from_pretrained(str(tmp_path)).generate(ids, max_new_tokens=20, eos_token_id=eos)

    np.testing.assert_array_equal(out, expected.numpy())
    assert 7 in out[0, ids.shape[1] :]


def test_generation_stops_at_the_checkpoint_eos(tmp_path: Path) -> None:
    save_model(tmp_path / 'free')
    ids = prompt(batch=1)
    free = StaticLMGenerator.from_pretrained(str(tmp_path / 'free')).generate(ids, max_new_tokens=20)
    eos = int(free[0, ids.shape[1] + 3])
    first = ids.shape[1] + int(np.argmax(free[0, ids.shape[1] :] == eos))
    save_model(tmp_path / 'eos', eos_token_id=eos)

    out = StaticLMGenerator.from_pretrained(str(tmp_path / 'eos')).generate(ids, max_new_tokens=20)

    np.testing.assert_array_equal(out, free[:, : first + 1])
    assert out[0, -1] == eos


@pytest.mark.parametrize('length, new, fits', [(10, MAX_POSITIONS - 9, True), (10, MAX_POSITIONS - 8, False)])
def test_prompt_and_new_tokens_must_fit_the_positions(tmp_path: Path, length: int, new: int, fits: bool) -> None:
    save_model(tmp_path)
    generator = StaticLMGenerator.from_pretrained(str(tmp_path))
    ids = prompt(batch=1, length=length)
    if fits:
        assert generator.generate(ids, max_new_tokens=new).shape == (1, length + new)
    else:
        with pytest.raises(
            ValueError, match=f'need {MAX_POSITIONS + 1} positions.*max_position_embeddings={MAX_POSITIONS}'
        ):
            generator.generate(ids, max_new_tokens=new)


def test_a_padded_batch_is_refused(tmp_path: Path) -> None:
    save_model(tmp_path)
    generator = StaticLMGenerator.from_pretrained(str(tmp_path))
    mask = np.ones((2, 5), dtype=np.int64)
    mask[1, :2] = 0
    with pytest.raises(ValueError, match='padded batches are not supported'):
        generator.generate(prompt(), max_new_tokens=3, attention_mask=mask)


def test_sampling_repeats_with_a_seed(tmp_path: Path) -> None:
    save_model(tmp_path)
    generator = StaticLMGenerator.from_pretrained(str(tmp_path))
    kwargs: dict[str, Any] = {'max_new_tokens': 30, 'do_sample': True, 'temperature': 2.0, 'top_k': 20, 'top_p': 0.9}

    first = generator.generate(prompt(), seed=0, **kwargs)

    np.testing.assert_array_equal(generator.generate(prompt(), seed=0, **kwargs), first)
    assert not np.array_equal(generator.generate(prompt(), seed=1, **kwargs), first)


@pytest.mark.parametrize('cut', [{'top_k': 1}, {'top_p': 1e-6}])
def test_sampling_from_the_top_token_alone_is_greedy(tmp_path: Path, cut: dict[str, Any]) -> None:
    save_model(tmp_path)
    generator = StaticLMGenerator.from_pretrained(str(tmp_path))
    greedy = generator.generate(prompt(), max_new_tokens=20)
    np.testing.assert_array_equal(
        generator.generate(prompt(), max_new_tokens=20, do_sample=True, seed=0, **cut), greedy
    )


class CountingBackend:
    """Scores token `(last + 1) % V` highest, so greedy generation counts up."""

    calls: ClassVar[list[tuple[str, dict[str, Any]]]] = []

    @property
    def num_threads(self) -> int:
        return 1

    @classmethod
    def from_pretrained(
        cls,
        model_name_or_path: str,
        *,
        revision: str | None = None,
        token: str | bool | None = None,
        **model_kwargs: Any,
    ) -> Self:
        cls.calls.append((model_name_or_path, model_kwargs))
        return cls()

    def logits(self, input_ids: np.ndarray, position_ids: np.ndarray) -> np.ndarray:
        scores = np.zeros((len(input_ids), V), dtype=np.float32)
        scores[np.arange(len(input_ids)), (input_ids[:, -1] + 1) % V] = 1.0
        return scores

    def reset(self) -> None:
        pass


def test_a_registered_backend_is_selected_by_name(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    save_model(tmp_path)
    monkeypatch.setitem(GENERATION_BACKENDS, 'counting', CountingBackend)
    monkeypatch.setattr(CountingBackend, 'calls', [])

    generator = StaticLMGenerator.from_pretrained(str(tmp_path), backend='counting', model_kwargs={'speed': 'fast'})

    assert CountingBackend.calls == [(str(tmp_path), {'speed': 'fast'})]
    np.testing.assert_array_equal(generator.generate([[V - 2]], max_new_tokens=3), [[V - 2, V - 1, 0, 1]])


def test_an_unknown_backend_is_refused(tmp_path: Path) -> None:
    save_model(tmp_path)
    with pytest.raises(ValueError, match=r"backend must be one of \['onnx', 'torch'\], got 'openvino'"):
        StaticLMGenerator.from_pretrained(str(tmp_path), backend='openvino')


def test_onnx_backend_without_onnxruntime_says_how_to_install_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    save_model(tmp_path)
    monkeypatch.setitem(sys.modules, 'onnxruntime', None)
    with pytest.raises(ImportError, match=r"backend='onnx' needs onnxruntime: pip install 'staticlms\[onnx\]'"):
        StaticLMGenerator.from_pretrained(str(tmp_path), backend='onnx')


def test_the_torch_backend_does_not_load_the_onnx_packages(tmp_path: Path) -> None:
    save_model(tmp_path)
    # A separate process: other tests import these packages.
    code = (
        'import sys, staticlms\n'
        'staticlms.export_onnx_model\n'
        f'staticlms.StaticLMGenerator.from_pretrained({str(tmp_path)!r}).generate([[1, 2]], max_new_tokens=2)\n'
        "print(*sorted(m for m in sys.modules if m.split('.')[0] in ('onnx', 'onnxruntime', 'onnxscript')))\n"
    )
    out = subprocess.run([sys.executable, '-c', code], check=True, capture_output=True, text=True).stdout
    assert out.split() == []


def test_a_checkpoint_without_a_generation_config_reads_eos_from_its_config(tmp_path: Path) -> None:
    # transformers builds the generation config from config.json then, and so does the generator.
    model = save_model(tmp_path, eos_token_id=3)
    (tmp_path / 'generation_config.json').unlink()
    generator = StaticLMGenerator.from_pretrained(str(tmp_path))
    assert generator.generation_config.eos_token_id == model.generation_config.eos_token_id == 3


UNSUPPORTED_VALUES: dict[str, Any] = {
    'repetition_penalty': 1.2,
    'encoder_repetition_penalty': 1.2,
    'no_repeat_ngram_size': 2,
    'encoder_no_repeat_ngram_size': 2,
    'bad_words_ids': [[3]],
    'sequence_bias': [[[3], -1.0]],
    'min_length': 5,
    'min_new_tokens': 3,
    'forced_bos_token_id': 1,
    'forced_eos_token_id': 2,
    'suppress_tokens': [3],
    'begin_suppress_tokens': [3],
    'exponential_decay_length_penalty': [5, 1.5],
    'remove_invalid_values': True,
    'guidance_scale': 1.5,
    'watermarking_config': {'greenlist_ratio': 0.25},
    'min_p': 0.1,
    'top_h': 0.5,
    'typical_p': 0.9,
    'epsilon_cutoff': 0.001,
    'eta_cutoff': 0.001,
    'num_beams': 2,
    'num_beam_groups': 2,
    'num_return_sequences': 2,
    'penalty_alpha': 0.6,
    'dola_layers': 'low',
    'constraints': [[3]],
    'force_words_ids': [[3]],
    'max_time': 1.0,
    'stop_strings': ['x'],
}


def write_generation_config(directory: Path, **settings: Any) -> None:
    path = directory / 'generation_config.json'
    path.write_text(json.dumps(json.loads(path.read_text()) | settings))


def test_every_unsupported_setting_has_a_refusal_case() -> None:
    assert UNSUPPORTED_VALUES.keys() == UNSUPPORTED_GENERATION_SETTINGS.keys()


@pytest.mark.parametrize('name', sorted(UNSUPPORTED_VALUES))
def test_a_generation_config_setting_the_generator_does_not_apply_is_refused(tmp_path: Path, name: str) -> None:
    save_model(tmp_path)
    # transformers itself refuses several sequences without sampling.
    sampling = {'do_sample': True} if name == 'num_return_sequences' else {}
    write_generation_config(tmp_path, **{name: UNSUPPORTED_VALUES[name]}, **sampling)
    with pytest.raises(ValueError, match=f"sets {{'{name}': .*remove them from generation_config.json, or use"):
        StaticLMGenerator.from_pretrained(str(tmp_path))


def test_sampling_settings_come_from_the_generation_config(tmp_path: Path) -> None:
    model = save_model(tmp_path)
    write_generation_config(tmp_path, do_sample=True, temperature=0.7, top_k=5, top_p=0.9)
    generator = StaticLMGenerator.from_pretrained(str(tmp_path))
    explicit: dict[str, Any] = {'do_sample': True, 'temperature': 0.7, 'top_k': 5, 'top_p': 0.9}

    np.testing.assert_array_equal(
        generator.generate(prompt(), max_new_tokens=20, seed=0),
        generator.generate(prompt(), max_new_tokens=20, seed=0, **explicit),
    )
    # An argument overrides the config: greedy, as generate is with do_sample=False.
    expected = model.generate(prompt(), attention_mask=torch.ones_like(prompt()), max_new_tokens=20, do_sample=False)
    np.testing.assert_array_equal(generator.generate(prompt(), max_new_tokens=20, do_sample=False), expected.numpy())


def test_sampling_without_top_k_keeps_transformers_default_of_50(tmp_path: Path) -> None:
    save_model(tmp_path)
    generator = StaticLMGenerator.from_pretrained(str(tmp_path))
    kwargs: dict[str, Any] = {'max_new_tokens': 20, 'do_sample': True, 'temperature': 5.0}
    np.testing.assert_array_equal(
        generator.generate(prompt(), seed=0, **kwargs), generator.generate(prompt(), seed=0, top_k=50, **kwargs)
    )
    assert not np.array_equal(
        generator.generate(prompt(), seed=0, **kwargs), generator.generate(prompt(), seed=0, top_k=0, **kwargs)
    )


SCORES = np.array([2.0, 1.0, 1.0, 0.5, 0.0, -1.0, 3.0, 3.0])
"""Fixed scores, with ties at no top-p cut of the cases: there transformers keeps the tie its sort puts first, and
`_sample` keeps every tied token."""


@pytest.mark.parametrize(
    'temperature, top_k, top_p', [(0.5, 0, 1.0), (0.7, 3, 1.0), (1.3, 0, 0.7), (2.0, 5, 0.7), (1.0, 50, 1.0)]
)
def test_sampling_draws_from_the_distribution_of_transformers_warpers(
    temperature: float, top_k: int, top_p: float
) -> None:
    logits = torch.tensor(SCORES[None], dtype=torch.float32)
    logits = TemperatureLogitsWarper(temperature)(None, logits)
    if top_k:
        logits = TopKLogitsWarper(top_k)(None, logits)
    if top_p < 1.0:
        logits = TopPLogitsWarper(top_p)(None, logits)
    expected = torch.softmax(logits, dim=-1)[0].numpy()
    draws = 40_000

    tokens = _sample(np.tile(SCORES, (draws, 1)), temperature, top_k, top_p, np.random.default_rng(0))

    observed = np.bincount(tokens, minlength=len(SCORES)) / draws
    assert 0.5 * np.abs(observed - expected).sum() < 0.01


def probabilities_before(scores: np.ndarray, temperature: float, top_k: int) -> tuple[np.ndarray, np.ndarray]:
    """The tokens that top-k kept and their probabilities, as `_sample` computed them one row at a time, in
    float64."""
    logits = scores.astype(np.float64) / temperature
    candidates = np.arange(len(logits))
    if 0 < top_k < len(logits):
        kth = np.partition(logits, -top_k)[-top_k]
        candidates = np.flatnonzero(logits >= kth)
    probs = np.exp(logits[candidates] - logits[candidates].max())
    return candidates, probs / probs.sum()


def drawn_by_the_rule(probs: np.ndarray, top_p: float, draws: np.ndarray) -> np.ndarray:
    """The columns that one row of probabilities drew with each of `draws` under the rule of before: top-p over a
    full sort, then the first kept column whose cumulative probability exceeds the draw times the kept total."""
    columns = np.arange(len(probs))
    if top_p < 1.0:
        ranked = np.sort(probs)[::-1]
        kept = int(np.searchsorted(np.cumsum(ranked) - ranked, top_p, side='left'))
        keep = probs >= ranked[kept - 1]
        columns, probs = columns[keep], probs[keep]
    cumulative = np.cumsum(probs)
    drawn = np.searchsorted(cumulative, draws * cumulative[-1], side='right')
    return columns[np.minimum(drawn, len(columns) - 1)]


def drawn_before(scores: np.ndarray, temperature: float, top_k: int, top_p: float, draws: np.ndarray) -> np.ndarray:
    """The tokens that one row of scores drew before with each of `draws`."""
    candidates, probs = probabilities_before(scores, temperature, top_k)
    return candidates[drawn_by_the_rule(probs, top_p, draws)]


class Draws:
    """Stands in for numpy's generator in `_sample`: `random(n)` returns the given numbers."""

    def __init__(self, draws: np.ndarray) -> None:
        self.draws = draws

    def random(self, size: int) -> np.ndarray:
        assert size == len(self.draws)
        return self.draws


def draws_across(probs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Numbers to draw with that land in the middle of the share of up to 400 of `probs` (the most likely and an
    even spread of the rest) in their cumulative distribution, then at both ends; and those shares (0 at the ends)."""
    chosen = np.unique(np.r_[np.argsort(probs)[-200:], np.linspace(0, len(probs) - 1, 200).astype(int)])
    shares = probs[chosen] / probs.sum()
    cumulative = np.cumsum(probs)[chosen] / probs.sum()
    return np.r_[cumulative - shares / 2, 0.0, np.nextafter(1.0, 0.0)], np.r_[shares, 0.0, 0.0]


def cut_to_top_k(scores: np.ndarray, top_k: int) -> bool:
    """Whether top-k keeps exactly `top_k` tokens of the row, which `_sample` computes in float64 as before."""
    ranked = np.sort(scores)
    return 0 < top_k < len(scores) and ranked[-top_k - 1] < ranked[-top_k]


TOP_P = (0.5, 0.95, 1 - 2**-53, 1.0)
"""1 - 2**-53 is short enough of 1 that rounding can leave the probabilities short of it."""


def large_vocabulary_rows() -> list[np.ndarray]:
    # Normal scores over 29,528 tokens; the scales take the nucleus at top_p=0.95 from most of the vocabulary to a
    # few tokens.
    rng = np.random.default_rng(0)
    return [(rng.standard_normal(29_528) * scale).astype(np.float32) for scale in (0.5, 2.0, 4.0, 8.0)]


EDGE_ROWS = {
    'ties at the top-p cut': np.log([0.4, 0.2, 0.2, 0.2]),
    'ties at the top-k cut': np.array([3.0, 2.0, 2.0, 2.0, 1.0]),
    'flat': np.zeros(1000),
    'one dominant token': np.r_[30.0, np.zeros(999)],
    'tokens scored -inf': np.array([1.0, 0.5, -np.inf, 0.0, -np.inf]),
    'one token': np.array([0.3]),
}
"""Rows where a cut falls among equal scores, or where the head of the distribution is all or none of it."""


def test_rows_cut_to_top_k_draw_the_tokens_they_drew_before() -> None:
    rows = [*large_vocabulary_rows(), *EDGE_ROWS.values()]
    for scores in rows:
        for setting in itertools.product((0.7, 1.3), (1, 2, 50), TOP_P):
            if not cut_to_top_k(scores, setting[1]):
                continue
            draws = draws_across(probabilities_before(scores, *setting[:2])[1])[0]
            got = _sample(np.tile(scores, (len(draws), 1)), *setting, cast(np.random.Generator, Draws(draws)))
            np.testing.assert_array_equal(got, drawn_before(scores, *setting, draws), err_msg=str(setting))


def test_a_seed_draws_the_tokens_it_drew_before_when_top_k_cuts_the_rows() -> None:
    rng = np.random.default_rng(0)
    scores = (rng.standard_normal((6, 29_528)) * 3).astype(np.float32)
    for setting in itertools.product((0.7, 1.3), (2, 50), TOP_P):
        expected_rng = np.random.default_rng(1)
        expected = [
            drawn_before(row, *setting, np.array([expected_rng.random()]))[0] for _ in range(3) for row in scores
        ]
        sample_rng = np.random.default_rng(1)
        tokens = np.concatenate([_sample(scores, *setting, sample_rng) for _ in range(3)])
        np.testing.assert_array_equal(tokens, expected, err_msg=str(setting))


def test_rows_tied_at_the_top_k_cut_draw_what_they_drew_before_to_float32_rounding() -> None:
    rng = np.random.default_rng(0)
    large = (rng.standard_normal(29_528) * 3).astype(np.float32)
    large[np.argsort(large)[-3]] = np.sort(large)[-2]  # the second and third highest tied
    rows = [(EDGE_ROWS['ties at the top-k cut'], 2), (EDGE_ROWS['ties at the top-k cut'], 3), (large, 2)]
    for scores, top_k in rows:
        assert not cut_to_top_k(scores, top_k)
        for temperature in (0.7, 1.3):
            # Top-p 1, so that rounding cannot move a top-p cut.
            setting = (temperature, top_k, 1.0)
            draws, shares = draws_across(probabilities_before(scores, temperature, top_k)[1])
            got = _sample(np.tile(scores, (len(draws), 1)), *setting, cast(np.random.Generator, Draws(draws)))
            # Rounding moves the bounds of a share by about 1e-7.
            wide = shares > 1e-5
            np.testing.assert_array_equal(got[wide], drawn_before(scores, *setting, draws)[wide], err_msg=str(setting))


def test_the_whole_vocabulary_has_the_probabilities_of_before_to_float32_rounding(tmp_path: Path) -> None:
    model = save_model(tmp_path)
    with torch.inference_mode():
        model_rows = list(model(prompt()).logits.reshape(-1, V).numpy())
    for scores in [*large_vocabulary_rows(), *EDGE_ROWS.values(), *model_rows]:
        for temperature in (0.7, 1.3):
            expected = probabilities_before(scores, temperature, 0)[1]
            got = _float32_probabilities(scores[None], temperature)[0]
            np.testing.assert_allclose(got, expected, rtol=1e-5, atol=1e-12)


def test_top_p_and_the_draw_follow_the_rule_of_before_on_the_same_probabilities() -> None:
    for scores in [*large_vocabulary_rows(), *EDGE_ROWS.values()]:
        probs = probabilities_before(scores, 1.0, 0)[1]
        draws = draws_across(probs)[0]
        for top_p in TOP_P:
            np.testing.assert_array_equal(
                _drawn(np.tile(probs, (len(draws), 1)), top_p, draws),
                drawn_by_the_rule(probs, top_p, draws),
                err_msg=str(top_p),
            )


def test_sampling_a_batch_with_top_k_takes_less_than_half_the_time_of_sampling_its_rows_one_by_one() -> None:
    # Sampling row by row, as the sampler did, selecting the top 50 of a whole vocabulary with np.partition, cost as
    # much as a decode step of 32 rows; torch.topk selects every row in one call. Fastest of 5 runs, each alternating
    # the two, to time the work and not the load of the machine.
    scores = (np.random.default_rng(0).standard_normal((32, 30_000)) * 3).astype(np.float32)
    draws = np.random.default_rng(0).random(len(scores))
    row_by_row, sampling = [], []
    for _ in range(5):
        start = time.perf_counter()
        [drawn_before(row, 1.0, 50, 1.0, draws[i : i + 1]) for i, row in enumerate(scores)]
        row_by_row.append(time.perf_counter() - start)
        start = time.perf_counter()
        _sample(scores, 1.0, 50, 1.0, np.random.default_rng(0))
        sampling.append(time.perf_counter() - start)

    assert min(sampling) < min(row_by_row) / 2


@pytest.mark.parametrize('top_k', [0, 50])
def test_sampling_takes_scores_reversed_or_read_only(top_k: int) -> None:
    scores = (np.random.default_rng(0).standard_normal((4, 1000)) * 3).astype(np.float32)
    expected = _sample(scores[:, ::-1].copy(), 1.0, top_k, 0.9, np.random.default_rng(0))
    read_only = scores[:, ::-1].copy()
    read_only.flags.writeable = False
    for view in (scores[:, ::-1], read_only):
        np.testing.assert_array_equal(_sample(view, 1.0, top_k, 0.9, np.random.default_rng(0)), expected)


def test_rows_of_a_batch_draw_what_each_draws_alone() -> None:
    # Rows cut to top_k and rows that keep more (a tie at the cut), in one batch.
    rng = np.random.default_rng(0)
    scores = (rng.standard_normal((6, 1000)) * 3).astype(np.float32)
    scores[[1, 4], :3] = scores[[1, 4]].max(axis=1, keepdims=True) + 1.0
    draws = rng.random(6)
    for setting in itertools.product((0.7, 1.3), (0, 2, 3, 50, 1000), TOP_P):
        alone = [
            _sample(row[None], *setting, cast(np.random.Generator, Draws(draws[i : i + 1])))[0]
            for i, row in enumerate(scores)
        ]
        batch = _sample(scores, *setting, cast(np.random.Generator, Draws(draws)))
        np.testing.assert_array_equal(batch, alone, err_msg=str(setting))


def test_a_generator_without_a_position_limit_checks_no_length() -> None:

    generator = StaticLMGenerator(CountingBackend(), GenerationConfig(), None)

    assert generator.generate([[0]], max_new_tokens=3 * MAX_POSITIONS).shape == (1, 1 + 3 * MAX_POSITIONS)


def test_torch_backend_num_threads_input_validation_and_cache_dispatch(tmp_path: Path) -> None:
    from transformers import DynamicCache

    from staticlms import StaticLMConfig, StaticLMForCausalLM
    from staticlms.generator import _make_model_cache
    from staticlms.models.mixer_body import MixerCache
    from tests.text_configs import SMALL_RWKV7

    gpt_model = save_model(tmp_path / 'gpt')
    backend = TorchBackend(gpt_model)
    assert backend.num_threads == torch.get_num_threads()
    assert isinstance(_make_model_cache(gpt_model), DynamicCache)

    rwkv_cfg = StaticLMConfig(vocab_size=V, embedding_size=8, input_embedding='static', text_config=SMALL_RWKV7)
    rwkv_model = StaticLMForCausalLM(rwkv_cfg, torch.randn(V, 8)).eval()
    assert isinstance(_make_model_cache(rwkv_model), MixerCache)

    for bad in (np.empty((2, 0), dtype=np.int64), np.empty((0, 2), dtype=np.int64), np.array([1, 2])):
        with pytest.raises(ValueError, match='non-empty'):
            backend.logits(bad, bad)
    with pytest.raises(ValueError, match='position_ids shape'):
        backend.logits(np.ones((1, 2), dtype=np.int64), np.zeros((1, 3), dtype=np.int64))
    backend.logits(np.ones((2, 2), dtype=np.int64), np.array([[0, 1], [0, 1]], dtype=np.int64))
    with pytest.raises(ValueError, match='batch size 1 differs from cached batch size 2'):
        backend.logits(np.ones((1, 1), dtype=np.int64), np.array([[2]], dtype=np.int64))
