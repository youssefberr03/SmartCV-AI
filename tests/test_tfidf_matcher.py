
import numpy as np
import pytest
import scipy.sparse as sparse

from ai_engine.matching.tfidf_models import (
    TfidfConfig
)

from ai_engine.matching.tfidf_matcher import (
    TfidfMatcher,
    technical_tokenize
)

from ai_engine.matching.build_tfidf_index import (
    build_document
)

from ai_engine.matching.tfidf_ranker import (
    prepare_candidate_text
)


@pytest.fixture
def documents():

    return [
        "Java Spring Boot PostgreSQL backend developer",
        "Python machine learning data science",
        "Accounting financial reporting audit",
        "Java Docker Kubernetes microservices"
    ]


@pytest.fixture
def metadata(documents):

    return [
        {
            "job_id": str(index),
            "job_title": f"Job {index}",
            "company": "Test Company",
            "language": "en"
        }
        for index in range(
            len(documents)
        )
    ]


@pytest.fixture
def matcher(documents, metadata):

    engine = TfidfMatcher(
        TfidfConfig(
            min_df=1,
            max_df=1.0,
            max_features=1000
        )
    )

    engine.fit(
        documents,
        metadata
    )

    return engine


def test_technical_tokenization():

    tokens = technical_tokenize(
        "C++ C# .NET Node.js React.js CI/CD"
    )

    assert tokens == [
        "c++",
        "c#",
        ".net",
        "node.js",
        "react.js",
        "ci/cd"
    ]


def test_matrix_dimensions(matcher):

    assert matcher.job_matrix.shape[0] == 4

    assert (
        matcher.job_matrix.shape[1]
        == len(matcher.feature_names)
    )


def test_sparse_matrix(matcher):

    assert sparse.isspmatrix_csr(
        matcher.job_matrix
    )


def test_float32_matrix(matcher):

    assert (
        matcher.job_matrix.dtype
        == np.float32
    )


def test_candidate_vector_shape(matcher):

    vector = matcher.transform_candidate(
        "Java PostgreSQL"
    )

    assert vector.shape == (
        1,
        matcher.job_matrix.shape[1]
    )


def test_identical_document(matcher, documents):

    vector = matcher.transform_candidate(
        documents[0]
    )

    scores = matcher.calculate_scores(
        vector
    )

    assert scores[0] == pytest.approx(
        1.0,
        abs=1e-6
    )


def test_disjoint_document(matcher):

    vector = matcher.transform_candidate(
        "Java"
    )

    scores = matcher.calculate_scores(
        vector
    )

    assert scores[2] == pytest.approx(0.0)


def test_score_range(matcher):

    vector = matcher.transform_candidate(
        "Java Docker Python"
    )

    scores = matcher.calculate_scores(
        vector
    )

    assert np.all(scores >= 0)

    assert np.all(scores <= 1)


def test_empty_candidate(matcher):

    results = matcher.rank("")

    assert results == []


def test_out_of_vocabulary(matcher):

    vector = matcher.transform_candidate(
        "zzunknowntermxx"
    )

    assert vector.nnz == 0

    assert matcher.rank(
        "zzunknowntermxx"
    ) == []


def test_ranking(matcher):

    results = matcher.rank(
        "Accounting financial reporting audit",
        top_k=3
    )

    assert results[0].job_id == "2"

    assert results[0].rank == 1


def test_top_k(matcher):

    results = matcher.rank(
        "Java Python Accounting",
        top_k=2
    )

    assert len(results) == 2


def test_positive_results_only(matcher):

    results = matcher.rank(
        "Java",
        top_k=10
    )

    assert all(
        item.cosine_score > 0
        for item in results
    )


def test_sorted_results(matcher):

    results = matcher.rank(
        "Java Spring Boot Docker"
    )

    scores = [
        item.cosine_score
        for item in results
    ]

    assert scores == sorted(
        scores,
        reverse=True
    )


def test_term_explanation(matcher):

    results = matcher.rank(
        "Java PostgreSQL"
    )

    terms = [
        term.term
        for term in results[0].top_terms
    ]

    assert "java" in terms

    assert "postgresql" in terms


def test_explanation_sum(matcher):

    results = matcher.rank(
        "Java Spring Boot PostgreSQL",
        top_terms=1000
    )

    first = results[0]

    total = sum(
        term.contribution
        for term in first.top_terms
    )

    assert total == pytest.approx(
        first.cosine_score,
        abs=1e-6
    )


def test_rare_term_weight():

    documents = [
        "common common kubernetes",
        "common java",
        "common python"
    ]

    engine = TfidfMatcher(
        TfidfConfig(
            min_df=1,
            max_df=1.0
        )
    )

    engine.fit(
        documents,
        [{}, {}, {}]
    )

    weights = dict(
        zip(
            engine.feature_names,
            engine.vectorizer.idf_
        )
    )

    assert (
        weights["kubernetes"]
        > weights["common"]
    )


def test_bigrams(matcher):

    assert (
        "spring boot"
        in matcher.feature_names
    )


def test_statistics(matcher):

    statistics = matcher.get_statistics()

    assert statistics["document_count"] == 4

    assert (
        statistics["non_zero_values"] > 0
    )

    assert (
        0 <= statistics["sparsity"] <= 1
    )


def test_save_and_load(matcher, tmp_path):

    before = matcher.rank(
        "Java PostgreSQL"
    )

    matcher.save(tmp_path)

    loaded = TfidfMatcher.load(
        tmp_path
    )

    after = loaded.rank(
        "Java PostgreSQL"
    )

    assert len(before) == len(after)

    assert (
        before[0].job_id
        == after[0].job_id
    )

    assert (
        before[0].cosine_score
        == pytest.approx(
            after[0].cosine_score
        )
    )


def test_corrupted_index(matcher, tmp_path):

    matcher.save(tmp_path)

    path = tmp_path / "job_metadata.json"

    path.write_text(
        "[]",
        encoding="utf-8"
    )

    with pytest.raises(
        ValueError,
        match="Corrupted index"
    ):

        TfidfMatcher.load(tmp_path)


def test_empty_corpus():

    with pytest.raises(ValueError):

        TfidfMatcher().fit([], [])


def test_metadata_mismatch():

    with pytest.raises(ValueError):

        TfidfMatcher().fit(
            ["Java", "Python"],
            [{}]
        )


def test_unfitted_matcher():

    with pytest.raises(RuntimeError):

        TfidfMatcher().rank("Java")


@pytest.mark.parametrize(
    "top_k",
    [0, -1]
)
def test_invalid_top_k(matcher, top_k):

    with pytest.raises(ValueError):

        matcher.rank(
            "Java",
            top_k=top_k
        )


def test_result_serialization(matcher):

    result = matcher.rank("Java")[0]

    data = result.to_dict()

    assert "cosine_score" in data

    assert "top_terms" in data


def test_job_document():

    document = build_document({
        "job_title": "Backend Developer",
        "cleaned_description": "Java and SQL"
    })

    assert document == (
        "Backend Developer\nJava and SQL"
    )


def test_candidate_professional_sections():

    text = (
        "CONTACT\n"
        "example@example.com\n"
        "SKILLS\n"
        "Java Python Docker\n"
        "INTERESTS\n"
        "Football"
    )

    result = prepare_candidate_text(
        text,
        "en"
    )

    assert "Java" in result

    assert "example@example.com" not in result

    assert "Football" not in result


def test_no_professional_sections():

    with pytest.raises(ValueError):

        prepare_candidate_text(
            "CONTACT\nexample@example.com",
            "en"
        )
