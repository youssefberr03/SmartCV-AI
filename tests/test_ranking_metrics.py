
import pytest

from ai_engine.evaluation.ranking_metrics import (
    precision_at_k,
    recall_at_k,
    hit_rate_at_k,
    reciprocal_rank_at_k,
    ndcg_at_k,
    evaluate_ranking
)


def test_precision():

    assert precision_at_k(
        ["A", "B", "C", "D"],
        {"A", "C"},
        4
    ) == 0.5


def test_recall():

    assert recall_at_k(
        ["A", "B"],
        {"A", "C", "D", "E"},
        2
    ) == 0.25


def test_hit_rate():

    assert hit_rate_at_k(
        ["A", "B"],
        {"B"},
        2
    ) == 1.0


def test_no_hit():

    assert hit_rate_at_k(
        ["A", "B"],
        {"C"},
        2
    ) == 0.0


def test_reciprocal_rank():

    assert reciprocal_rank_at_k(
        ["A", "B", "C"],
        {"C"},
        3
    ) == pytest.approx(1 / 3)


def test_perfect_ndcg():

    assert ndcg_at_k(
        ["A", "B", "C"],
        {"A", "B"},
        3
    ) == pytest.approx(1.0)


def test_ndcg_order():

    first = ndcg_at_k(
        ["A", "B", "C"],
        {"A"},
        3
    )

    second = ndcg_at_k(
        ["B", "C", "A"],
        {"A"},
        3
    )

    assert first > second


def test_empty_ranking():

    result = evaluate_ranking(
        [],
        {"A"},
        ks=(5,)
    )

    assert all(
        value == 0
        for value in result.values()
    )


def test_empty_ground_truth():

    result = evaluate_ranking(
        ["A", "B"],
        set(),
        ks=(2,)
    )

    assert all(
        value == 0
        for value in result.values()
    )


def test_short_ranking():

    assert precision_at_k(
        ["A"],
        {"A"},
        5
    ) == 0.2


def test_duplicate_ids():

    with pytest.raises(ValueError):

        precision_at_k(
            ["A", "A"],
            {"A"},
            2
        )


def test_invalid_k():

    with pytest.raises(ValueError):

        precision_at_k(
            ["A"],
            {"A"},
            0
        )


def test_multiple_k_values():

    result = evaluate_ranking(
        ["A", "B", "C"],
        {"A", "C"},
        ks=(5, 10, 20)
    )

    assert len(result) == 15

    assert "ndcg@10" in result

    assert "recall@20" in result
