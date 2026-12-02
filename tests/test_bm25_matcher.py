
import json

import numpy as np
import pytest
import scipy.sparse as sparse

from ai_engine.matching.bm25_models import (
    BM25Config
)

from ai_engine.matching.bm25_matcher import (
    BM25Matcher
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

    engine = BM25Matcher(
        BM25Config(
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


def test_idf_positive():

    result = BM25Matcher.calculate_idf(
        document_count=10,
        document_frequency=10
    )

    assert result > 0


def test_rare_term_idf():

    rare = BM25Matcher.calculate_idf(
        100,
        2
    )

    frequent = BM25Matcher.calculate_idf(
        100,
        90
    )

    assert rare > frequent


def test_idf_formula():

    value = BM25Matcher.calculate_idf(
        10,
        2
    )

    expected = np.log(
        1 + (10 - 2 + 0.5) / (2 + 0.5)
    )

    assert value == pytest.approx(
        expected
    )


def test_frequency_saturation():

    first = BM25Matcher.term_weight(
        1, 100, 100, 1
    )

    second = BM25Matcher.term_weight(
        2, 100, 100, 1
    )

    tenth = BM25Matcher.term_weight(
        10, 100, 100, 1
    )

    eleventh = BM25Matcher.term_weight(
        11, 100, 100, 1
    )

    assert second > first

    assert (
        second - first
        > eleventh - tenth
    )


def test_zero_frequency():

    result = BM25Matcher.term_weight(
        0, 100, 100, 1
    )

    assert result == 0


def test_length_normalization():

    short = BM25Matcher.term_weight(
        5, 100, 500, 1
    )

    long = BM25Matcher.term_weight(
        5, 1000, 500, 1
    )

    assert short > long


def test_b_zero():

    short = BM25Matcher.term_weight(
        5, 100, 500, 1, b=0
    )

    long = BM25Matcher.term_weight(
        5, 1000, 500, 1, b=0
    )

    assert short == pytest.approx(long)


def test_matrix_dimensions(matcher):

    assert matcher.job_matrix.shape[0] == 4

    assert (
        matcher.job_matrix.shape[1]
        == len(matcher.vocabulary)
    )


def test_sparse_matrix(matcher):

    assert sparse.isspmatrix_csc(
        matcher.job_matrix
    )


def test_float32_matrix(matcher):

    assert (
        matcher.job_matrix.dtype
        == np.float32
    )


def test_document_lengths(matcher):

    assert len(
        matcher.document_lengths
    ) == 4

    assert (
        matcher.average_document_length
        > 0
    )


def test_query_tokenization(matcher):

    terms = matcher.get_query_terms(
        "Java C++ C# .NET Node.js CI/CD"
    )

    assert {
        "java",
        "c++",
        "c#",
        ".net",
        "node.js",
        "ci/cd"
    }.issubset(terms)


def test_query_unique_terms(matcher):

    terms = matcher.get_query_terms(
        "Java Java Java SQL"
    )

    assert terms == {
        "java",
        "sql"
    }


def test_ranking(matcher):

    results = matcher.rank(
        "Accounting financial reporting audit"
    )

    assert results[0].job_id == "2"

    assert results[0].rank == 1


def test_disjoint_document(matcher):

    scores = matcher.calculate_scores(
        "Java"
    )

    assert scores[2] == 0


def test_nonnegative_scores(matcher):

    scores = matcher.calculate_scores(
        "Java Docker Python"
    )

    assert np.all(scores >= 0)


def test_score_shape(matcher):

    scores = matcher.calculate_scores(
        "Java"
    )

    assert scores.shape == (4,)


def test_empty_query(matcher):

    assert matcher.rank("") == []


def test_out_of_vocabulary(matcher):

    results = matcher.rank(
        "zzunknowntermxx"
    )

    assert results == []


def test_repeated_query_terms(matcher):

    first = matcher.calculate_scores(
        "Java"
    )

    second = matcher.calculate_scores(
        "Java Java Java"
    )

    assert np.allclose(
        first,
        second
    )


def test_top_k(matcher):

    results = matcher.rank(
        "Java Python Accounting",
        top_k=2
    )

    assert len(results) == 2


def test_positive_results_only(matcher):

    results = matcher.rank("Java")

    assert all(
        item.bm25_score > 0
        for item in results
    )


def test_sorted_results(matcher):

    results = matcher.rank(
        "Java Spring Boot Docker"
    )

    scores = [
        item.bm25_score
        for item in results
    ]

    assert scores == sorted(
        scores,
        reverse=True
    )


def test_explanation(matcher):

    results = matcher.rank(
        "Java PostgreSQL"
    )

    terms = {
        term.term
        for term in results[0].top_terms
    }

    assert "java" in terms

    assert "postgresql" in terms


def test_explanation_sum(matcher):

    results = matcher.rank(
        "Java Spring Boot PostgreSQL",
        top_terms=1000
    )

    first = results[0]

    total = sum(
        item.contribution
        for item in first.top_terms
    )

    assert total == pytest.approx(
        first.bm25_score,
        abs=1e-6
    )


def test_matrix_formula():

    engine = BM25Matcher(
        BM25Config(
            min_df=1,
            max_df=1.0
        )
    )

    documents = [
        "java java",
        "java sql"
    ]

    engine.fit(
        documents,
        [{}, {}]
    )

    scores = engine.calculate_scores(
        "java"
    )

    idf = engine.calculate_idf(
        2,
        2
    )

    expected = engine.term_weight(
        frequency=2,
        document_length=2,
        average_length=2,
        idf=idf
    )

    assert scores[0] == pytest.approx(
        expected,
        abs=1e-6
    )


def test_statistics(matcher):

    statistics = matcher.get_statistics()

    assert statistics["document_count"] == 4

    assert statistics["non_zero_values"] > 0

    assert (
        0 <= statistics["sparsity"] <= 1
    )


def test_save_and_load(matcher, tmp_path):

    before = matcher.calculate_scores(
        "Java PostgreSQL"
    )

    matcher.save(tmp_path)

    loaded = BM25Matcher.load(
        tmp_path
    )

    after = loaded.calculate_scores(
        "Java PostgreSQL"
    )

    assert np.allclose(
        before,
        after
    )

    assert sparse.isspmatrix_csc(
        loaded.job_matrix
    )


def test_loaded_explanation(matcher, tmp_path):

    matcher.save(tmp_path)

    loaded = BM25Matcher.load(
        tmp_path
    )

    results = loaded.rank(
        "Accounting audit"
    )

    terms = {
        term.term
        for term in results[0].top_terms
    }

    assert "accounting" in terms

    assert "audit" in terms


def test_corrupted_index(matcher, tmp_path):

    matcher.save(tmp_path)

    path = (
        tmp_path / "vocabulary.json"
    )

    path.write_text(
        "{}",
        encoding="utf-8"
    )

    with pytest.raises(
        ValueError,
        match="Corrupted index"
    ):

        BM25Matcher.load(
            tmp_path
        )


def test_empty_corpus():

    with pytest.raises(ValueError):

        BM25Matcher().fit([], [])


def test_metadata_mismatch():

    with pytest.raises(ValueError):

        BM25Matcher().fit(
            ["Java", "Python"],
            [{}]
        )


def test_unfitted_matcher():

    with pytest.raises(RuntimeError):

        BM25Matcher().rank(
            "Java"
        )


@pytest.mark.parametrize(
    "value",
    [0, -1, float("inf"), float("nan")]
)
def test_invalid_k1(value):

    with pytest.raises(ValueError):

        BM25Matcher(
            BM25Config(k1=value)
        )


@pytest.mark.parametrize(
    "value",
    [-0.1, 1.1, float("nan")]
)
def test_invalid_b(value):

    with pytest.raises(ValueError):

        BM25Matcher(
            BM25Config(b=value)
        )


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

    result = matcher.rank(
        "Java"
    )[0]

    data = result.to_dict()

    assert "bm25_score" in data

    assert "top_terms" in data

    json.dumps(data)
