
import json
import math
import re

from pathlib import Path
from collections import Counter
from dataclasses import asdict

import numpy as np
import gensim

from gensim.models import Word2Vec

from sklearn.feature_extraction.text import (
    ENGLISH_STOP_WORDS
)

from .tfidf_matcher import (
    technical_tokenize,
    FRENCH_STOP_WORDS,
    file_sha256
)

from .word2vec_models import (
    Word2VecConfig,
    Word2VecMatch,
    SemanticTermMatch
)


STOP_WORDS = (
    set(ENGLISH_STOP_WORDS)
    | FRENCH_STOP_WORDS
)


def tokenize_document(text):

    return [
        token
        for token in technical_tokenize(text)
        if (
            token not in STOP_WORDS
            and not token.isdigit()
        )
    ]


def tokenize_sentences(text):

    sentences = re.split(
        r"\n+|(?<=[.!?])\s+",
        text
    )

    for sentence in sentences:

        tokens = tokenize_document(
            sentence
        )

        if tokens:

            yield tokens


class SentenceCorpus:

    def __init__(self, documents):

        self.documents = documents

    def __iter__(self):

        for document in self.documents:

            yield from tokenize_sentences(
                document
            )


class Word2VecMatcher:

    INDEX_VERSION = 1

    def __init__(self, config=None):

        self.config = (
            config if config is not None
            else Word2VecConfig()
        )

        self.validate_config()

        self.vocabulary = {}
        self.feature_names = None

        self.word_vectors = None
        self.idf_weights = None

        self.job_vectors = None
        self.job_metadata = []

    def validate_config(self):

        values = [
            self.config.vector_size,
            self.config.window,
            self.config.min_count,
            self.config.epochs,
            self.config.workers,
            self.config.negative
        ]

        if any(value <= 0 for value in values):

            raise ValueError(
                "Word2Vec parameters must "
                "be strictly positive"
            )

        if self.config.sg not in {0, 1}:

            raise ValueError(
                "sg must be 0 or 1"
            )

        if (
            not math.isfinite(self.config.sample)
            or self.config.sample < 0
        ):

            raise ValueError(
                "sample must be finite "
                "and non-negative"
            )

    @staticmethod
    def normalize_vector(vector):

        vector = np.asarray(
            vector,
            dtype=np.float32
        )

        norm = np.linalg.norm(vector)

        if norm == 0:

            return np.zeros_like(
                vector
            )

        return vector / norm

    def ensure_word_vectors(self):

        if (
            self.word_vectors is None
            or self.idf_weights is None
            or self.feature_names is None
        ):

            raise RuntimeError(
                "Word2Vec model has not "
                "been trained"
            )

    def ensure_fitted(self):

        self.ensure_word_vectors()

        if self.job_vectors is None:

            raise RuntimeError(
                "Document index has not "
                "been built"
            )

    def fit(self, documents, metadata):

        if not documents:

            raise ValueError(
                "Cannot train an empty corpus"
            )

        if len(documents) != len(metadata):

            raise ValueError(
                "Documents and metadata must "
                "have the same length"
            )

        corpus = SentenceCorpus(documents)

        print("Building Word2Vec vocabulary...")

        model = Word2Vec(
            vector_size=self.config.vector_size,
            window=self.config.window,
            min_count=self.config.min_count,
            workers=self.config.workers,
            sg=self.config.sg,
            negative=self.config.negative,
            sample=self.config.sample,
            seed=self.config.seed,
            epochs=self.config.epochs
        )

        model.build_vocab(corpus)

        if len(model.wv) == 0:

            raise ValueError(
                "Empty Word2Vec vocabulary. "
                "Try reducing min_count."
            )

        print(
            f"Vocabulary size: {len(model.wv)}"
        )

        print("Training Word2Vec model...")

        model.train(
            corpus,
            total_examples=model.corpus_count,
            epochs=self.config.epochs
        )

        self.feature_names = list(
            model.wv.index_to_key
        )

        self.vocabulary = dict(
            model.wv.key_to_index
        )

        self.word_vectors = np.array(
            model.wv.vectors,
            dtype=np.float32,
            copy=True
        )

        # Keep inference vectors only.
        # The training model is no longer needed.
        del model

        print("Calculating IDF weights...")

        document_frequency = np.zeros(
            len(self.vocabulary),
            dtype=np.int64
        )

        for document in documents:

            indices = {
                self.vocabulary[token]
                for token in tokenize_document(
                    document
                )
                if token in self.vocabulary
            }

            if indices:

                document_frequency[
                    list(indices)
                ] += 1

        self.idf_weights = (
            np.log(
                (1 + len(documents))
                / (1 + document_frequency)
            )
            + 1
        ).astype(np.float32)

        self.job_metadata = list(metadata)

        print("Building document embeddings...")

        self.job_vectors = np.zeros(
            (
                len(documents),
                self.config.vector_size
            ),
            dtype=np.float32
        )

        for index, document in enumerate(
            documents
        ):

            self.job_vectors[index] = (
                self.embed_text(document)
            )

            if (index + 1) % 10000 == 0:

                print(
                    f"Embedded: {index + 1}"
                    f"/{len(documents)}"
                )

        return self.job_vectors

    def embed_text(self, text):

        self.ensure_word_vectors()

        if not isinstance(text, str):

            raise TypeError(
                "Text must be a string"
            )

        counts = Counter(
            tokenize_document(text)
        )

        indices = []
        weights = []

        for token, count in counts.items():

            if token not in self.vocabulary:

                continue

            index = self.vocabulary[token]

            weight = (
                self.idf_weights[index]
                * (1 + math.log(count))
            )

            indices.append(index)
            weights.append(weight)

        if not indices:

            return np.zeros(
                self.config.vector_size,
                dtype=np.float32
            )

        vectors = self.word_vectors[
            indices
        ]

        weights = np.asarray(
            weights,
            dtype=np.float32
        )

        document_vector = np.average(
            vectors,
            axis=0,
            weights=weights
        )

        return self.normalize_vector(
            document_vector
        )

    def get_word_vector(self, word):

        self.ensure_word_vectors()

        word = word.lower().strip()

        if word not in self.vocabulary:

            raise KeyError(
                f"Unknown word: {word}"
            )

        return self.word_vectors[
            self.vocabulary[word]
        ].copy()

    def word_similarity(
        self,
        first_word,
        second_word
    ):

        first = self.normalize_vector(
            self.get_word_vector(first_word)
        )

        second = self.normalize_vector(
            self.get_word_vector(second_word)
        )

        return float(
            np.clip(
                np.dot(first, second),
                -1.0,
                1.0
            )
        )

    def most_similar(
        self,
        word,
        top_n=10
    ):

        self.ensure_word_vectors()

        if top_n <= 0:

            raise ValueError(
                "top_n must be positive"
            )

        word = word.lower().strip()

        query = self.normalize_vector(
            self.get_word_vector(word)
        )

        norms = np.linalg.norm(
            self.word_vectors,
            axis=1
        )

        scores = np.divide(
            self.word_vectors @ query,
            norms,
            out=np.zeros_like(norms),
            where=norms > 0
        )

        scores = np.clip(
            scores,
            -1.0,
            1.0
        )

        scores[
            self.vocabulary[word]
        ] = -np.inf

        order = np.argsort(
            -scores,
            kind="stable"
        )

        return [
            {
                "word": self.feature_names[index],
                "similarity": float(scores[index])
            }
            for index in order
            if np.isfinite(scores[index])
        ][:top_n]

    def calculate_scores(
        self,
        candidate_text
    ):

        self.ensure_fitted()

        vector = self.embed_text(
            candidate_text
        )

        if not np.any(vector):

            return np.zeros(
                len(self.job_metadata),
                dtype=np.float32
            )

        scores = (
            self.job_vectors @ vector
        )

        return np.clip(
            scores,
            -1.0,
            1.0
        )

    def select_important_terms(
        self,
        text,
        limit=30
    ):

        self.ensure_word_vectors()

        counts = Counter(
            tokenize_document(text)
        )

        terms = [
            (
                token,
                float(
                    self.idf_weights[
                        self.vocabulary[token]
                    ]
                    * (1 + math.log(count))
                )
            )
            for token, count in counts.items()
            if token in self.vocabulary
        ]

        terms.sort(
            key=lambda item: (
                -item[1],
                item[0]
            )
        )

        return [
            token
            for token, _ in terms[:limit]
        ]

    def explain_match(
        self,
        candidate_text,
        job_text,
        top_n=10,
        max_terms=30,
        min_similarity=0.6
    ):

        if top_n <= 0 or max_terms <= 0:

            raise ValueError(
                "Term limits must be positive"
            )

        candidate_terms = (
            self.select_important_terms(
                candidate_text,
                limit=max_terms
            )
        )

        job_terms = (
            self.select_important_terms(
                job_text,
                limit=max_terms
            )
        )

        if not candidate_terms or not job_terms:

            return []

        candidate_vectors = np.stack([
            self.normalize_vector(
                self.get_word_vector(term)
            )
            for term in candidate_terms
        ])

        job_vectors = np.stack([
            self.normalize_vector(
                self.get_word_vector(term)
            )
            for term in job_terms
        ])

        similarities = (
            candidate_vectors
            @ job_vectors.T
        )

        matches = []

        for i, candidate_term in enumerate(
            candidate_terms
        ):

            for j, job_term in enumerate(
                job_terms
            ):

                # Highlight different but
                # semantically related terms.
                if candidate_term == job_term:

                    continue

                similarity = float(
                    np.clip(
                        similarities[i, j],
                        -1.0,
                        1.0
                    )
                )

                if similarity < min_similarity:

                    continue

                matches.append(
                    SemanticTermMatch(
                        candidate_term=candidate_term,
                        job_term=job_term,
                        similarity=similarity
                    )
                )

        matches.sort(
            key=lambda item: (
                -item.similarity,
                item.candidate_term,
                item.job_term
            )
        )

        return matches[:top_n]

    def rank(
        self,
        candidate_text,
        top_k=10
    ):

        self.ensure_fitted()

        if top_k <= 0:

            raise ValueError(
                "top_k must be positive"
            )

        scores = self.calculate_scores(
            candidate_text
        )

        positive_indices = np.flatnonzero(
            scores > 0
        )

        order = np.lexsort(
            (
                positive_indices,
                -scores[positive_indices]
            )
        )

        selected = positive_indices[
            order[:top_k]
        ]

        results = []

        for rank, index in enumerate(
            selected,
            start=1
        ):

            index = int(index)

            metadata = self.job_metadata[index]

            results.append(
                Word2VecMatch(
                    job_id=metadata.get("job_id"),

                    job_title=metadata.get(
                        "job_title", ""
                    ),

                    company=metadata.get("company"),

                    language=metadata.get(
                        "language",
                        "unknown"
                    ),

                    cosine_score=float(
                        scores[index]
                    ),

                    rank=rank
                )
            )

        return results

    def get_statistics(self):

        self.ensure_fitted()

        norms = np.linalg.norm(
            self.job_vectors,
            axis=1
        )

        return {
            "document_count": len(
                self.job_metadata
            ),

            "vocabulary_size": len(
                self.vocabulary
            ),

            "vector_size":
                self.config.vector_size,

            "zero_vector_documents": int(
                np.sum(norms == 0)
            ),

            "word_vectors_memory_mb": round(
                self.word_vectors.nbytes / 1024**2,
                2
            ),

            "job_vectors_memory_mb": round(
                self.job_vectors.nbytes / 1024**2,
                2
            ),

            "idf_memory_mb": round(
                self.idf_weights.nbytes / 1024**2,
                2
            )
        }

    def save(self, directory):

        self.ensure_fitted()

        directory = Path(directory)

        directory.mkdir(
            parents=True,
            exist_ok=True
        )

        vocabulary_path = (
            directory / "vocabulary.json"
        )

        metadata_path = (
            directory / "job_metadata.json"
        )

        word_vectors_path = (
            directory / "word_vectors.npy"
        )

        idf_path = (
            directory / "idf_weights.npy"
        )

        job_vectors_path = (
            directory / "job_vectors.npy"
        )

        vocabulary_path.write_text(
            json.dumps(
                self.feature_names,
                ensure_ascii=False
            ),
            encoding="utf-8"
        )

        metadata_path.write_text(
            json.dumps(
                self.job_metadata,
                ensure_ascii=False
            ),
            encoding="utf-8"
        )

        np.save(
            word_vectors_path,
            self.word_vectors,
            allow_pickle=False
        )

        np.save(
            idf_path,
            self.idf_weights,
            allow_pickle=False
        )

        np.save(
            job_vectors_path,
            self.job_vectors,
            allow_pickle=False
        )

        manifest = {
            "index_version": self.INDEX_VERSION,

            "gensim_version": gensim.__version__,

            "config": asdict(self.config),

            "statistics": self.get_statistics(),

            "files": {
                path.name: file_sha256(path)
                for path in [
                    vocabulary_path,
                    metadata_path,
                    word_vectors_path,
                    idf_path,
                    job_vectors_path
                ]
            }
        }

        (
            directory / "manifest.json"
        ).write_text(
            json.dumps(
                manifest,
                indent=4
            ),
            encoding="utf-8"
        )

    @classmethod
    def load(cls, directory):

        directory = Path(directory)

        manifest = json.loads(
            (
                directory / "manifest.json"
            ).read_text(
                encoding="utf-8"
            )
        )

        if (
            manifest["index_version"]
            != cls.INDEX_VERSION
        ):

            raise ValueError(
                "Unsupported Word2Vec index version"
            )

        expected_files = {
            "vocabulary.json",
            "job_metadata.json",
            "word_vectors.npy",
            "idf_weights.npy",
            "job_vectors.npy"
        }

        if set(manifest["files"]) != expected_files:

            raise ValueError(
                "Invalid index manifest"
            )

        for filename, expected_hash in (
            manifest["files"].items()
        ):

            if (
                file_sha256(directory / filename)
                != expected_hash
            ):

                raise ValueError(
                    f"Corrupted index file: {filename}"
                )

        matcher = cls(
            Word2VecConfig(
                **manifest["config"]
            )
        )

        matcher.feature_names = json.loads(
            (
                directory / "vocabulary.json"
            ).read_text(
                encoding="utf-8"
            )
        )

        matcher.vocabulary = {
            word: index
            for index, word in enumerate(
                matcher.feature_names
            )
        }

        matcher.job_metadata = json.loads(
            (
                directory / "job_metadata.json"
            ).read_text(
                encoding="utf-8"
            )
        )

        matcher.word_vectors = np.load(
            directory / "word_vectors.npy",
            allow_pickle=False
        )

        matcher.idf_weights = np.load(
            directory / "idf_weights.npy",
            allow_pickle=False
        )

        matcher.job_vectors = np.load(
            directory / "job_vectors.npy",
            allow_pickle=False,
            mmap_mode="r"
        )

        vocabulary_size = len(
            matcher.feature_names
        )

        vector_size = (
            matcher.config.vector_size
        )

        if len(matcher.vocabulary) != vocabulary_size:

            raise ValueError(
                "Duplicate vocabulary entries"
            )

        if matcher.word_vectors.shape != (
            vocabulary_size,
            vector_size
        ):

            raise ValueError(
                "Invalid word vectors shape"
            )

        if matcher.idf_weights.shape != (
            vocabulary_size,
        ):

            raise ValueError(
                "Invalid IDF weights shape"
            )

        if matcher.job_vectors.shape != (
            len(matcher.job_metadata),
            vector_size
        ):

            raise ValueError(
                "Invalid document vectors shape"
            )

        return matcher
