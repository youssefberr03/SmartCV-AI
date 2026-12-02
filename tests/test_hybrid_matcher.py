
import pytest

from ai_engine.matching.hybrid_matcher import (
    weighted_rrf
)

from ai_engine.matching.hybrid_models import (
    HybridConfig,
    HybridMatch
)

from ai_engine.recommendations.recommendation_engine import (
    RecommendationEngine
)


def test_rrf_single_algorithm():

    result = weighted_rrf(
        {"tfidf": ["A", "B", "C"]},
        {"tfidf": 1.0}
    )

    assert result[0][0] == "A"


def test_rrf_consensus():

    result = weighted_rrf(
        {
            "tfidf": ["A", "B", "C"],
            "bm25": ["B", "A", "D"],
            "jaccard": ["B", "C"]
        },
        {
            "tfidf": 0.3,
            "bm25": 0.3,
            "jaccard": 0.4
        }
    )

    assert result[0][0] == "B"


def test_rrf_weight_priority():

    result = weighted_rrf(
        {
            "tfidf": ["A", "B"],
            "bm25": ["B", "A"]
        },
        {
            "tfidf": 0.9,
            "bm25": 0.1
        }
    )

    assert result[0][0] == "A"


def test_rrf_duplicate():

    result = weighted_rrf(
        {"tfidf": ["A", "A", "B"]},
        {"tfidf": 1.0}
    )

    assert len(result) == 2

    assert result[0][1] == pytest.approx(
        1 / 61
    )


def test_rrf_zero_weight():

    result = weighted_rrf(
        {
            "tfidf": ["A"],
            "bm25": ["B"]
        },
        {
            "tfidf": 1,
            "bm25": 0
        }
    )

    assert [item[0] for item in result] == ["A"]


def test_rrf_invalid_constant():

    with pytest.raises(ValueError):

        weighted_rrf(
            {"tfidf": ["A"]},
            {"tfidf": 1},
            constant=0
        )


def test_rrf_invalid_weight():

    with pytest.raises(ValueError):

        weighted_rrf(
            {"tfidf": ["A"]},
            {"tfidf": -1}
        )


def test_rrf_empty_ranking():

    result = weighted_rrf(
        {"tfidf": []},
        {"tfidf": 1}
    )

    assert result == []


def test_config_weights():

    config = HybridConfig()

    assert sum(
        config.get_weights().values()
    ) == pytest.approx(1.0)


def test_recommendation_skill_gap():

    match = HybridMatch(
        job_id="1",
        job_title="Software Engineer",
        company="Test Company",
        source_path="test.json",
        hybrid_score=0.01,
        required_coverage=0.5,
        missing_required_skills=[
            {"id": "docker", "label": "Docker"}
        ]
    )

    result = RecommendationEngine().generate(
        {},
        match
    )

    assert (
        result["assessment"]
        == "partial_skill_overlap"
    )

    assert "Docker" in (
        result["skill_gaps"][0]
    )


def test_recommendation_unknown_coverage():

    match = HybridMatch(
        job_id="1",
        job_title="Accountant",
        company=None,
        source_path="test.json",
        hybrid_score=0.01
    )

    result = RecommendationEngine().generate(
        {},
        match
    )

    assert result["assessment"] == (
        "insufficient_requirement_data"
    )


def test_experience_requires_review():

    match = HybridMatch(
        job_id="1",
        job_title="Accountant",
        company=None,
        source_path="test.json",
        hybrid_score=0.01,
        minimum_experience_years=5
    )

    result = RecommendationEngine().generate(
        {"total_experience_years": 3},
        match
    )

    assert (
        result["experience"]["status"]
        == "review_required"
    )

    assert (
        result["experience"]["estimated_gap_years"]
        == 2
    )
