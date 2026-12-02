
import json

import numpy as np
import pytest

from ai_engine.matching.word2vec_models import (
    Word2VecConfig
)

from ai_engine.matching.word2vec_matcher import (
    Word2VecMatcher,
    SentenceCorpus,
    tokenize_document,
    tokenize_sentences
)


@pytest.fixture(scope="module")
def documents():

    base = [
        "Java Spring Boot backend developer "
        "PostgreSQL database programming",

        "Python machine learning data science "
        "artificial intelligence models",

        "Accounting financial reporting audit "
        "ledger finance accountant",

        "Java Docker Kubernetes microservices "
        "software programming",

        "Accounting financial statements "
        "ledger bookkeeping audit",

        "Marketing advertising sales "
        "customer campaigns"
    ]

    return base * 20


@pytest.fixture(scope="module")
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


@pytest.fixture(scope="module")
def matcher(documents, metadata):

    engine = Word2VecMatcher(
        Word2VecConfig(
            vector_size=30,
            window=3,
            min_count=1,
            epochs=15,
            workers=1,
            seed=42
        )
    )

    engine.fit(
        documents,
        metadata
    )

    return engine


def test_tokenization():

    assert tokenize_document(
        "Java and Python"
    ) == ["java", "python"]


def test_technical_tokenization():

    tokens = tokenize_document(
        "C++ C# .NET Node.js CI/CD"
    )

    assert {
        "c++",
        "c#",
        ".net",
        "node.js",
        "ci/cd"
    }.issubset(tokens)


def test_numeric_tokens_removed():

    tokens = tokenize_document(
        "Java 2026 123 SQL"
    )

    assert "2026" not in tokens

    assert "123" not in tokens


def test_sentence_tokenization():

    sentences = list(
        tokenize_sentences(
            "Java developer.\nPython engineer."
        )
    )

    assert len(sentences) == 2


def test_restartable_corpus():

    corpus = SentenceCorpus([
        "Java developer",
        "SQL database"
    ])

    first = list(corpus)
    second = list(corpus)

    assert first == second


def test_vocabulary(matcher):

    assert "java" in matcher.vocabulary

    assert "accounting" in matcher.vocabulary


def test_word_vector_shape(matcher):

    vector = matcher.get_word_vector(
        "java"
    )

    assert vector.shape == (30,)


def test_word_vector_dtype(matcher):

    vector = matcher.get_word_vector(
        "java"
    )

    assert vector.dtype == np.float32


def test_unknown_word(matcher):

    with pytest.raises(KeyError):

        matcher.get_word_vector(
            "zzunknowntermxx"
        )


def test_document_vector_shape(matcher):

    vector = matcher.embed_text(
        "Java SQL"
    )

    assert vector.shape == (30,)


def test_normalized_document_vector(matcher):

    vector = matcher.embed_text(
        "Java PostgreSQL database"
    )

    assert np.linalg.norm(
        vector
    ) == pytest.approx(
        1.0,
        abs=1e-6
    )


def test_empty_document(matcher):

    vector = matcher.embed_text("")

    assert not np.any(vector)


def test_unknown_document(matcher):

    vector = matcher.embed_text(
        "zzunknowntermxx"
    )

    assert not np.any(vector)


def test_job_matrix_shape(matcher, documents):

    assert matcher.job_vectors.shape == (
        len(documents),
        30
    )


def test_identical_document(matcher, documents):

    scores = matcher.calculate_scores(
        documents[0]
    )

    assert scores[0] == pytest.approx(
        1.0,
        abs=1e-6
    )


def test_score_range(matcher):

    scores = matcher.calculate_scores(
        "Java Docker accounting"
    )

    assert np.all(scores >= -1)

    assert np.all(scores <= 1)


def test_same_word_similarity(matcher):

    score = matcher.word_similarity(
        "java",
        "java"
    )

    assert score == pytest.approx(
        1.0,
        abs=1e-6
    )


def test_word_similarity_symmetry(matcher):

    first = matcher.word_similarity(
        "java",
        "python"
    )

    second = matcher.word_similarity(
        "python",
        "java"
    )

    assert first == pytest.approx(
        second,
        abs=1e-6
    )


def test_most_similar(matcher):

    results = matcher.most_similar(
        "accounting",
        top_n=5
    )

    assert len(results) == 5

    assert all(
        item["word"] != "accounting"
        for item in results
    )


def test_neighbors_sorted(matcher):

    results = matcher.most_similar(
        "java",
        top_n=5
    )

    scores = [
        item["similarity"]
        for item in results
    ]

    assert scores == sorted(
        scores,
        reverse=True
    )


def test_top_k(matcher):

    results = matcher.rank(
        "Java Spring Boot backend developer",
        top_k=5
    )

    assert len(results) == 5


def test_ranking_identical_document(
    matcher,
    documents
):

    results = matcher.rank(
        documents[0],
        top_k=1
    )

    index = int(
        results[0].job_id
    )

    assert (
        documents[index]
        == documents[0]
    )


def test_empty_query(matcher):

    assert matcher.rank("") == []


def test_unknown_query(matcher):

    assert matcher.rank(
        "zzunknowntermxx"
    ) == []


def test_explanation_limits(matcher):

    results = matcher.explain_match(
        "Java programming",
        "Docker software developer",
        top_n=2,
        min_similarity=-1.0
    )

    assert len(results) == 2


def test_explanation_excludes_identical_terms(
    matcher
):

    results = matcher.explain_match(
        "Java",
        "Java",
        min_similarity=-1.0
    )

    assert results == []


def test_empty_explanation(matcher):

    assert matcher.explain_match(
        "",
        "Java SQL"
    ) == []


def test_statistics(matcher, documents):

    statistics = matcher.get_statistics()

    assert statistics["document_count"] == (
        len(documents)
    )

    assert statistics["vector_size"] == 30

    assert statistics["vocabulary_size"] > 0


def test_save_and_load(matcher, tmp_path):

    before = matcher.calculate_scores(
        "Accounting financial audit"
    )

    matcher.save(tmp_path)

    loaded = Word2VecMatcher.load(
        tmp_path
    )

    after = loaded.calculate_scores(
        "Accounting financial audit"
    )

    assert np.allclose(
        before,
        after
    )


def test_loaded_word_similarity(
    matcher,
    tmp_path
):

    matcher.save(tmp_path)

    loaded = Word2VecMatcher.load(
        tmp_path
    )

    assert loaded.word_similarity(
        "accounting",
        "finance"
    ) == pytest.approx(
        matcher.word_similarity(
            "accounting",
            "finance"
        ),
        abs=1e-6
    )


def test_corrupted_index(matcher, tmp_path):

    matcher.save(tmp_path)

    (
        tmp_path / "vocabulary.json"
    ).write_text(
        "[]",
        encoding="utf-8"
    )

    with pytest.raises(
        ValueError,
        match="Corrupted index"
    ):

        Word2VecMatcher.load(
            tmp_path
        )


def test_empty_corpus():

    with pytest.raises(ValueError):

        Word2VecMatcher().fit(
            [],
            []
        )


def test_metadata_mismatch():

    with pytest.raises(ValueError):

        Word2VecMatcher().fit(
            ["Java", "Python"],
            [{}]
        )


def test_unfitted_matcher():

    with pytest.raises(RuntimeError):

        Word2VecMatcher().rank(
            "Java"
        )


@pytest.mark.parametrize(
    "vector_size",
    [0, -1]
)
def test_invalid_vector_size(vector_size):

    with pytest.raises(ValueError):

        Word2VecMatcher(
            Word2VecConfig(
                vector_size=vector_size
            )
        )


@pytest.mark.parametrize(
    "sg",
    [-1, 2]
)
def test_invalid_architecture(sg):

    with pytest.raises(ValueError):

        Word2VecMatcher(
            Word2VecConfig(
                sg=sg
            )
        )


def test_invalid_top_k(matcher):

    with pytest.raises(ValueError):

        matcher.rank(
            "Java",
            top_k=0
        )


def test_result_serialization(matcher):

    result = matcher.rank(
        "Java Spring Boot"
    )[0]

    data = result.to_dict()

    assert "cosine_score" in data

    assert "semantic_matches" in data

    json.dumps(data)
