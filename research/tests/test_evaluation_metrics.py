import pytest
import torch

from staticlms_research.eval_metrics import bag_overlap, bigram_overlap, quarter_means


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
