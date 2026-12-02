
import json

import numpy as np
import pytest

from ai_engine.matching.transformer_models import (
    TransformerConfig
)

from ai_engine.matching.transformer_matcher import (
    TransformerMatcher
)


class FakeTokenizer:

    def __init__(self):

        self.vocabulary = {}

        self.reverse_vocabulary = {}

    def num_special_tokens_to_add(
        self,
        pair=False
    ):

        return 2

    def encode(
        self,
        text,
        add_special_tokens=False,
        truncation=False,
        **kwargs
    ):

        tokens = text.lower().split()

        ids = []

        for token in tokens:

            if token not in self.vocabulary:

                index = (
                    len(self.vocabulary) + 10
                )

                self.vocabulary[token] = index

                self.reverse_vocabulary[
                    index
                ] = token

            ids.append(
                self.vocabulary[token]
            )

        if add_special_tokens:

            ids = [1] + ids + [2]

        return ids

    def decode(
        self,
        ids,
        **kwargs
    ):

        return " ".join(
            self.reverse_vocabulary[index]
            for index in ids
            if index in self.reverse_vocabulary
        )


class FakeTransformer:

    def __init__(self):

        self.tokenizer = FakeTokenizer()

        self.max_seq_length = 128

    def get_sentence_embedding_dimension(self):

        return 3

    def encode(
        self,
        passages,
        **kwargs
    ):

        vectors = []

        for text in passages:

            words = text.lower().split()

            vector = np.array([
                sum(
                    word in {
                        "accounting",
                        "accountant",
                        "finance",
                        "financial",
                        "audit"
                    }
                    for word in words
                ),

                sum(
                    word in {
                        "java",
                        "python",
                        "developer",
                        "software"
                    }
                    for word in words
                ),

                sum(
                    word in {
                        "marketing",
                        "advertising",
                        "sales"
                    }
                    for word in words
                )
            ], dtype=np.float32)

            norm = np.linalg.norm(vector)

            if norm > 0:

                vector /= norm

            vectors.append(vector)

        return np.asarray(
            vectors,
            dtype=np.float32
        )


@pytest.fixture
def matcher():

    return TransformerMatcher(
        config=TransformerConfig(
            chunk_size=4,
            chunk_overlap=1,
            batch_size=2
        ),

        model=FakeTransformer()
    )


@pytest.fixture
def indexed_matcher(matcher):

    documents = [
        "accounting finance audit",
        "java python developer",
        "marketing advertising sales"
    ]

    vectors = matcher.embed_documents(
        documents
    )

    metadata = [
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

    matcher.set_index(
        vectors,
        metadata
    )

    return matcher


def test_empty_text(matcher):

    assert matcher.split_text("") == []


def test_invalid_text(matcher):

    with pytest.raises(TypeError):

        matcher.split_text(None)


def test_short_text(matcher):

    chunks = matcher.split_text(
        "accounting finance audit"
    )

    assert len(chunks) == 1


def test_chunk_overlap(matcher):

    chunks = matcher.split_text(
        "one two three four five six seven"
    )

    assert chunks == [
        "one two three four",
        "four five six seven"
    ]


def test_chunk_boundary(matcher):

    chunks = matcher.split_text(
        "one two three four"
    )

    assert len(chunks) == 1


def test_no_extra_trailing_chunk(matcher):

    chunks = matcher.split_text(
        "one two three four five"
    )

    assert chunks == [
        "one two three four",
        "four five"
    ]


def test_passage_encoding(matcher):

    vectors = matcher.encode_passages([
        "accounting",
        "java"
    ])

    assert vectors.shape == (2, 3)


def test_empty_passage_encoding(matcher):

    vectors = matcher.encode_passages([])

    assert vectors.shape == (0, 3)


def test_embedding_shape(matcher):

    vector = matcher.embed_text(
        "accounting finance"
    )

    assert vector.shape == (3,)


def test_embedding_dtype(matcher):

    vector = matcher.embed_text(
        "accounting"
    )

    assert vector.dtype == np.float32


def test_normalized_embedding(matcher):

    vector = matcher.embed_text(
        "accounting finance java"
    )

    assert np.linalg.norm(
        vector
    ) == pytest.approx(
        1.0,
        abs=1e-6
    )


def test_empty_embedding(matcher):

    vector = matcher.embed_text("")

    assert not np.any(vector)


def test_batch_embeddings(matcher):

    vectors = matcher.embed_documents([
        "accounting",
        "java",
        "marketing"
    ])

    assert vectors.shape == (3, 3)


def test_empty_document_batch(matcher):

    vectors = matcher.embed_documents([])

    assert vectors.shape == (0, 3)


def test_batch_consistency(matcher):

    texts = [
        "accounting finance",
        "java python",
        "marketing sales"
    ]

    batch_vectors = (
        matcher.embed_documents(texts)
    )

    individual_vectors = np.stack([
        matcher.embed_text(text)
        for text in texts
    ])

    assert np.allclose(
        batch_vectors,
        individual_vectors
    )


def test_index_metadata_mismatch(matcher):

    with pytest.raises(ValueError):

        matcher.set_index(
            np.zeros(
                (2, 3),
                dtype=np.float32
            ),
            [{}]
        )


def test_unfitted_matcher(matcher):

    with pytest.raises(RuntimeError):

        matcher.rank("accounting")


def test_score_shape(indexed_matcher):

    scores = indexed_matcher.calculate_scores(
        "accounting"
    )

    assert scores.shape == (3,)


def test_identical_document(indexed_matcher):

    scores = indexed_matcher.calculate_scores(
        "accounting finance audit"
    )

    assert scores[0] == pytest.approx(
        1.0,
        abs=1e-6
    )


def test_disjoint_document(indexed_matcher):

    scores = indexed_matcher.calculate_scores(
        "accounting"
    )

    assert scores[1] == 0


def test_semantic_ranking(indexed_matcher):

    results = indexed_matcher.rank(
        "accountant financial"
    )

    assert results[0].job_id == "0"


def test_technical_ranking(indexed_matcher):

    results = indexed_matcher.rank(
        "software developer"
    )

    assert results[0].job_id == "1"


def test_empty_query(indexed_matcher):

    assert indexed_matcher.rank("") == []


def test_top_k(indexed_matcher):

    results = indexed_matcher.rank(
        "accounting java marketing",
        top_k=2
    )

    assert len(results) == 2


def test_invalid_top_k(indexed_matcher):

    with pytest.raises(ValueError):

        indexed_matcher.rank(
            "accounting",
            top_k=0
        )


def test_score_range(indexed_matcher):

    scores = indexed_matcher.calculate_scores(
        "accounting marketing java"
    )

    assert np.all(scores >= -1)

    assert np.all(scores <= 1)


def test_passage_explanation(matcher):

    matches = matcher.explain_match(
        "accounting finance",
        "accountant financial audit",
        top_n=1
    )

    assert len(matches) == 1

    assert matches[0].similarity == (
        pytest.approx(
            1.0,
            abs=1e-6
        )
    )


def test_empty_explanation(matcher):

    assert matcher.explain_match(
        "",
        "accounting"
    ) == []


def test_irrelevant_explanation(matcher):

    assert matcher.explain_match(
        "java",
        "accounting",
        min_similarity=0.5
    ) == []


def test_explanation_limit(matcher):

    matches = matcher.explain_match(
        "accounting finance audit accountant "
        "financial accounting finance audit",

        "financial accountant audit finance "
        "accounting finance financial audit",

        top_n=1
    )

    assert len(matches) == 1


def test_statistics(indexed_matcher):

    statistics = (
        indexed_matcher.get_statistics()
    )

    assert statistics["document_count"] == 3

    assert statistics["vector_size"] == 3

    assert (
        statistics["zero_vector_documents"]
        == 0
    )


@pytest.mark.parametrize(
    "size, overlap",
    [
        (0, 0),
        (10, -1),
        (10, 10),
        (10, 11)
    ]
)
def test_invalid_chunk_config(
    size,
    overlap
):

    with pytest.raises(ValueError):

        TransformerMatcher(
            config=TransformerConfig(
                chunk_size=size,
                chunk_overlap=overlap
            ),

            model=FakeTransformer()
        )


def test_model_token_limit():

    with pytest.raises(ValueError):

        TransformerMatcher(
            config=TransformerConfig(
                chunk_size=128,
                chunk_overlap=20
            ),

            model=FakeTransformer()
        )


def test_invalid_batch_size():

    with pytest.raises(ValueError):

        TransformerMatcher(
            config=TransformerConfig(
                batch_size=0
            ),

            model=FakeTransformer()
        )


def test_result_serialization(indexed_matcher):

    result = indexed_matcher.rank(
        "accounting"
    )[0]

    data = result.to_dict()

    assert "cosine_score" in data

    assert "passage_matches" in data

    json.dumps(data)
