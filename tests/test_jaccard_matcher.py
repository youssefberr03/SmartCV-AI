
import json
import pytest

from ai_engine.matching.jaccard_matcher import (
    JaccardMatcher,
    make_skills
)

from ai_engine.matching.matching_models import (
    MatchingWeights
)

from ai_engine.matching.job_ranker import (
    JobRanker
)


@pytest.fixture
def matcher():

    return JaccardMatcher()


def candidate(*skills):

    return {
        "skills": make_skills(*skills)
    }


def job(
    required=(),
    preferred=(),
    unspecified=()
):

    return {
        "required_skills":
            make_skills(*required),

        "preferred_skills":
            make_skills(*preferred),

        "unspecified_skills":
            make_skills(*unspecified)
    }


def test_identical_sets(matcher):

    result = matcher.match(
        candidate("Java", "SQL"),
        job(required=("Java", "SQL"))
    )

    assert result.jaccard_score == 1

    assert result.required_coverage == 1


def test_disjoint_sets(matcher):

    result = matcher.match(
        candidate("Python"),
        job(required=("Java",))
    )

    assert result.jaccard_score == 0

    assert result.matched_skill_count == 0


def test_partial_overlap(matcher):

    result = matcher.match(
        candidate("Java", "Python", "SQL"),
        job(required=("Java", "Docker"))
    )

    assert result.jaccard_score == 0.25


def test_jaccard_symmetry(matcher):

    first = {"Java", "Python"}
    second = {"Java", "SQL", "Docker"}

    assert matcher.calculate_jaccard(
        first, second
    ) == matcher.calculate_jaccard(
        second, first
    )


def test_required_coverage(matcher):

    result = matcher.match(
        candidate("Java", "SQL"),
        job(
            required=("Java", "Docker")
        )
    )

    assert result.required_coverage == 0.5


def test_preferred_coverage(matcher):

    result = matcher.match(
        candidate("Docker"),
        job(
            preferred=("Docker", "AWS")
        )
    )

    assert result.preferred_coverage == 0.5


def test_unspecified_coverage(matcher):

    result = matcher.match(
        candidate("Python"),
        job(
            unspecified=("Python", "Java")
        )
    )

    assert result.unspecified_coverage == 0.5


def test_empty_candidate(matcher):

    result = matcher.match(
        candidate(),
        job(required=("Java",))
    )

    assert result.jaccard_score == 0

    assert result.required_coverage == 0

    assert result.warnings


def test_empty_job(matcher):

    result = matcher.match(
        candidate("Java"),
        job()
    )

    assert result.jaccard_score == 0

    assert result.weighted_coverage_score is None


def test_both_empty(matcher):

    result = matcher.match(
        candidate(),
        job()
    )

    assert result.jaccard_score is None

    assert result.weighted_jaccard_score is None

    assert result.coverage_score is None


def test_no_required_skills(matcher):

    result = matcher.match(
        candidate("Java"),
        job(preferred=("Java",))
    )

    assert result.required_coverage is None


def test_additional_candidate_skills(matcher):

    result = matcher.match(
        candidate(
            "Java",
            "Python",
            "SQL",
            "Docker"
        ),
        job(required=("Java", "SQL"))
    )

    assert result.jaccard_score == 0.5

    assert result.coverage_score == 1

    assert result.required_coverage == 1


def test_missing_required_skills(matcher):

    result = matcher.match(
        candidate("Java"),
        job(required=("Java", "Docker"))
    )

    assert len(
        result.missing_required_skills
    ) == 1

    assert (
        result.missing_required_skills[0]["label"]
    ) == "Docker"


def test_duplicate_skills(matcher):

    result = matcher.match(
        candidate("Java", "Java"),
        job(required=("Java", "Java"))
    )

    assert result.candidate_skill_count == 1

    assert result.job_skill_count == 1

    assert result.jaccard_score == 1


def test_weighted_coverage(matcher):

    result = matcher.match(
        candidate("Java"),
        job(
            required=("Java",),
            preferred=("Docker",)
        )
    )

    assert result.weighted_coverage_score == (
        pytest.approx(3 / 5)
    )


def test_weighted_jaccard(matcher):

    result = matcher.match(
        candidate("Java", "Python"),
        job(
            required=("Java",),
            preferred=("Docker",)
        )
    )

    assert result.weighted_jaccard_score == (
        pytest.approx(3 / 6)
    )


def test_custom_weights():

    matcher = JaccardMatcher(
        MatchingWeights(
            required=5,
            preferred=1,
            unspecified=1
        )
    )

    result = matcher.match(
        candidate("Java"),
        job(
            required=("Java",),
            preferred=("Docker",)
        )
    )

    assert result.weighted_coverage_score == (
        pytest.approx(5 / 6)
    )


@pytest.mark.parametrize(
    "invalid_weight",
    [0, -1, float("inf"), float("nan")]
)
def test_invalid_weights(invalid_weight):

    with pytest.raises(ValueError):

        JaccardMatcher(
            MatchingWeights(
                required=invalid_weight
            )
        )


def test_negated_candidate_skills(matcher):

    profile = candidate("Java")

    profile["negated_skills"] = make_skills(
        "Docker"
    )

    result = matcher.match(
        profile,
        job(required=("Docker",))
    )

    assert result.matched_skill_count == 0


def test_learning_skills_excluded(matcher):

    profile = candidate("Java")

    profile["learning_skills"] = make_skills(
        "Python"
    )

    result = matcher.match(
        profile,
        job(required=("Python",))
    )

    assert result.required_coverage == 0


def test_candidate_conflict_excluded(matcher):

    profile = candidate("Java", "Docker")

    profile["conflicting_skills"] = make_skills(
        "Docker"
    )

    result = matcher.match(
        profile,
        job(required=("Docker",))
    )

    assert result.matched_skill_count == 0


def test_job_conflict_excluded(matcher):

    profile = job(required=("Java",))

    profile["conflicting_skills"] = make_skills(
        "Docker"
    )

    result = matcher.match(
        candidate("Java", "Docker"),
        profile
    )

    assert result.job_skill_count == 1

    assert result.required_coverage == 1


def test_cross_category_conflict(matcher):

    result = matcher.match(
        candidate("Java"),
        job(
            required=("Java",),
            preferred=("Java",)
        )
    )

    assert result.job_skill_count == 0


def test_matching_by_id(matcher):

    candidate_profile = {
        "skills": [
            {
                "id": "esco:123",
                "label": "French label"
            }
        ]
    }

    job_profile = {
        "required_skills": [
            {
                "id": "esco:123",
                "label": "English label"
            }
        ]
    }

    result = matcher.match(
        candidate_profile,
        job_profile
    )

    assert result.jaccard_score == 1


def test_same_label_different_ids(matcher):

    candidate_profile = {
        "skills": [
            {"id": "id:1", "label": "Java"}
        ]
    }

    job_profile = {
        "required_skills": [
            {"id": "id:2", "label": "Java"}
        ]
    }

    result = matcher.match(
        candidate_profile,
        job_profile
    )

    assert result.jaccard_score == 0


def test_result_serialization(matcher):

    result = matcher.match(
        candidate("Java"),
        job(required=("Java", "SQL"))
    )

    data = result.to_dict()

    assert data["matched_skill_count"] == 1

    assert data["missing_skill_count"] == 1

    json.dumps(data)


def test_job_ranking(tmp_path):

    jobs = [
        (
            "job_a",
            job(required=("Java", "Python"))
        ),
        (
            "job_b",
            job(required=("Java",))
        ),
        (
            "job_c",
            job(required=("Docker",))
        )
    ]

    paths = []

    for job_id, profile in jobs:

        profile["job_id"] = job_id

        profile["job_title"] = job_id

        path = tmp_path / f"{job_id}.json"

        path.write_text(
            json.dumps(profile),
            encoding="utf-8"
        )

        paths.append(path)

    ranker = JobRanker()

    report = ranker.rank(
        candidate_profile=candidate("Java"),
        job_paths=paths,
        top_k=2
    )

    assert report["analyzed_jobs"] == 3

    assert report["successful_matches"] == 3

    assert report["returned_jobs"] == 2

    assert (
        report["results"][0]["job_id"]
    ) == "job_b"

    assert (
        report["results"][1]["job_id"]
    ) == "job_a"


def test_invalid_job_file(tmp_path):

    ranker = JobRanker()

    report = ranker.rank(
        candidate_profile=candidate("Java"),
        job_paths=[
            tmp_path / "missing.json"
        ]
    )

    assert report["failed_jobs"] == 1

    assert report["returned_jobs"] == 0
