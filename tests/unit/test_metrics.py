import pytest

from rag.evaluation.metrics import hit_at_k, reciprocal_rank, summarize


@pytest.mark.parametrize(
    ("relevance", "k", "expected"),
    [
        ([True, False], 1, True),
        ([False, True], 1, False),
        ([False, True], 2, True),
        ([False, False], 5, False),
    ],
)
def test_hit_at_k(relevance, k, expected):
    assert hit_at_k(relevance, k) is expected


@pytest.mark.parametrize(
    ("relevance", "expected"),
    [
        ([True, False], 1.0),
        ([False, False, True], 1 / 3),
        ([False, False], 0.0),
    ],
)
def test_reciprocal_rank(relevance, expected):
    assert reciprocal_rank(relevance) == expected


def test_summarize():
    hit_at, mrr = summarize(
        ([True, False, False], [False, True, False]),
        (1, 3),
    )

    assert hit_at == {1: 0.5, 3: 1.0}
    assert mrr == 0.75


def test_hit_at_k_rejects_non_positive_k():
    with pytest.raises(ValueError, match="k must be greater than 0"):
        hit_at_k([True], 0)
