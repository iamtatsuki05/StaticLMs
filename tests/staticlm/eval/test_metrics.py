import numpy as np
import pytest
import torch

from staticlm.eval.metrics import bag_overlap, bigram_overlap, bootstrap_interval, quarter_means, token_cross_entropy


def test_bootstrap_interval_brackets_the_mean() -> None:
    values = np.random.default_rng(0).normal(2.0, 0.5, size=400)
    result = bootstrap_interval(values, num_samples=500, seed=0)
    assert result['mean'] == pytest.approx(values.mean())
    assert result['ci_low'] < result['mean'] < result['ci_high']
    assert result == bootstrap_interval(values, num_samples=500, seed=0)


@pytest.mark.parametrize('size', [7, 400])
def test_bootstrap_interval_matches_the_prelim_definition(size: int) -> None:
    """Same draws and percentiles as `boot` in the preliminary `sd.py`, so reported intervals stay comparable."""
    values = np.random.default_rng(1).exponential(1.0, size=size)
    means = values[np.random.default_rng(5).integers(0, size, (300, size))].mean(axis=1)

    result = bootstrap_interval(values, num_samples=300, seed=5)

    assert result['ci_low'] == pytest.approx(np.percentile(means, 2.5), abs=1e-12)
    assert result['ci_high'] == pytest.approx(np.percentile(means, 97.5), abs=1e-12)


def test_bootstrap_of_one_window_has_no_width() -> None:
    assert bootstrap_interval(np.array([2.5])) == {'mean': 2.5, 'ci_low': 2.5, 'ci_high': 2.5}


def test_bootstrap_of_a_constant_has_no_width() -> None:
    assert bootstrap_interval(np.full(10, 3.0)) == {'mean': 3.0, 'ci_low': 3.0, 'ci_high': 3.0}


def test_token_cross_entropy_of_uniform_logits_is_log_vocab() -> None:
    ce = token_cross_entropy(torch.zeros(2, 5, 7), torch.zeros(2, 5, dtype=torch.long))
    assert ce.shape == (2, 5)
    torch.testing.assert_close(ce, torch.full((2, 5), float(np.log(7))))


def test_quarter_means_average_each_part() -> None:
    values = torch.arange(8.0).repeat(2, 1)
    assert [q.tolist() for q in quarter_means(values)] == [[0.5, 0.5], [2.5, 2.5], [4.5, 4.5], [6.5, 6.5]]


def test_bag_overlap_counts_repeats_once_per_match() -> None:
    reference = torch.tensor([[1, 2, 2, 3]])
    assert bag_overlap(torch.tensor([[2, 2, 2, 2]]), reference).tolist() == [0.5]
    assert bag_overlap(torch.tensor([[3, 2, 1, 2]]), reference).tolist() == [1.0]


def test_bigram_overlap_depends_on_order() -> None:
    reference = torch.tensor([[1, 2, 3, 4]])
    assert bigram_overlap(reference, reference).tolist() == [1.0]
    assert bigram_overlap(torch.tensor([[4, 3, 2, 1]]), reference).tolist() == [0.0]
    assert bigram_overlap(torch.tensor([[1, 2, 9, 4]]), reference).tolist() == pytest.approx([1 / 3])
