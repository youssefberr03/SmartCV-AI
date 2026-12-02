
import json
import math

from pathlib import Path
from dataclasses import asdict

import numpy as np
import scipy.sparse as sparse
import sklearn

from sklearn.feature_extraction.text import (
    CountVectorizer,
    ENGLISH_STOP_WORDS
)

from .tfidf_matcher import (
    technical_tokenize,
    FRENCH_STOP_WORDS,
    file_sha256
)

from .bm25_models import (
    BM25Config,
    BM25Match,
    BM25TermContribution
)


class BM25Matcher:

    INDEX_VERSION = 1

    def __init__(self, config=None):

        self.config = (
            config if config is not None
            else BM25Config()
        )

        self.validate_config()

        stop_words = sorted(
            set(ENGLISH_STOP_WORDS)
            | FRENCH_STOP_WORDS
        )

        self.vectorizer = CountVectorizer(
            tokenizer=technical_tokenize,
            token_pattern=None,
            lowercase=True,
            stop_words=stop_words,
            max_features=self.config.max_features,
            min_df=self.config.min_df,
            max_df=self.config.max_df,
            ngram_range=self.config.ngram_range,
            dtype=np.float32
        )

        self.analyzer = self.vectorizer.build_analyzer()

        self.vocabulary = {}
        self.feature_names = None

        self.job_matrix = None
        self.job_metadata = []

        self.document_lengths = None
        self.average_document_length = 0.0

    def validate_config(self):

        if (
            not math.isfinite(self.config.k1)
            or self.config.k1 <= 0
        ):

            raise ValueError(
                "k1 must be finite and positive"
            )

        if not 0 <= self.config.b <= 1:

            raise ValueError(
                "b must be between 0 and 1"
            )

        if self.config.max_features <= 0:

            raise ValueError(
                "max_features must be positive"
            )

        if self.config.min_df <= 0:

            raise ValueError(
                "min_df must be positive"
            )

        if not 0 < self.config.max_df <= 1:

            raise ValueError(
                "max_df must be between 0 and 1"
            )

    @staticmethod
    def calculate_idf(
        document_count,
        document_frequency
    ):

        frequency = np.asarray(
            document_frequency,
            dtype=np.float64
        )

        return np.log1p(
            (
                document_count
                - frequency
                + 0.5
            )
            / (frequency + 0.5)
        )

    @staticmethod
    def term_weight(
        frequency,
        document_length,
        average_length,
        idf,
        k1=1.5,
        b=0.75
    ):

        if frequency <= 0:

            return 0.0

        if average_length <= 0:

            return 0.0

        normalization = (
            1 - b
            + b * document_length / average_length
        )

        return (
            idf
            * frequency
            * (k1 + 1)
            / (
                frequency
                + k1 * normalization
            )
        )

    def fit(self, documents, metadata):

        if not documents:

            raise ValueError(
                "Cannot build an empty BM25 index"
            )

        if len(documents) != len(metadata):

            raise ValueError(
                "Documents and metadata must "
                "have the same length"
            )

        print("Counting document terms...")

        counts = (
            self.vectorizer.fit_transform(
                documents
            ).tocsc()
        )

        self.vocabulary = dict(
            self.vectorizer.vocabulary_
        )

        self.feature_names = (
            self.vectorizer.get_feature_names_out()
        )

        self.job_metadata = list(metadata)

        print("Calculating document lengths...")

        # Count analyzed terms before vocabulary pruning.
        self.document_lengths = np.fromiter(
            (
                len(self.analyzer(document))
                for document in documents
            ),
            dtype=np.int32,
            count=len(documents)
        )

        self.average_document_length = float(
            self.document_lengths.mean()
        )

        if self.average_document_length <= 0:

            raise ValueError(
                "Average document length is zero"
            )

        document_count = counts.shape[0]

        document_frequency = np.diff(
            counts.indptr
        )

        idf_values = self.calculate_idf(
            document_count,
            document_frequency
        )

        length_normalization = (
            self.config.k1
            * (
                1 - self.config.b
                + self.config.b
                * self.document_lengths
                / self.average_document_length
            )
        )

        print("Calculating BM25 weights...")

        # CSC columns correspond to individual terms.
        # Each column stores only documents
        # containing that term.
        for term_index in range(counts.shape[1]):

            start = counts.indptr[term_index]

            end = counts.indptr[term_index + 1]

            if start == end:

                continue

            document_indices = counts.indices[
                start:end
            ]

            frequencies = counts.data[
                start:end
            ]

            weighted_values = (
                idf_values[term_index]
                * frequencies
                * (self.config.k1 + 1)
                / (
                    frequencies
                    + length_normalization[
                        document_indices
                    ]
                )
            )

            counts.data[start:end] = (
                weighted_values
            )

        counts.eliminate_zeros()
        counts.sort_indices()

        self.job_matrix = counts

        return self.job_matrix

    def ensure_fitted(self):

        if (
            self.job_matrix is None
            or self.feature_names is None
        ):

            raise RuntimeError(
                "BM25 index has not been built"
            )

    def get_query_terms(self, text):

        if not isinstance(text, str):

            raise TypeError(
                "Candidate text must be a string"
            )

        return set(
            self.analyzer(text)
        )

    def get_query_indices(self, text):

        self.ensure_fitted()

        terms = self.get_query_terms(text)

        return sorted(
            self.vocabulary[term]
            for term in terms
            if term in self.vocabulary
        )

    def calculate_scores(self, candidate_text):

        self.ensure_fitted()

        query_indices = self.get_query_indices(
            candidate_text
        )

        scores = np.zeros(
            self.job_matrix.shape[0],
            dtype=np.float64
        )

        # Retrieve postings directly from the
        # inverted index for each query term.
        for term_index in query_indices:

            start = self.job_matrix.indptr[
                term_index
            ]

            end = self.job_matrix.indptr[
                term_index + 1
            ]

            document_indices = (
                self.job_matrix.indices[start:end]
            )

            weights = self.job_matrix.data[
                start:end
            ]

            scores[document_indices] += weights

        return scores

    def explain_match(
        self,
        candidate_text,
        job_index,
        top_n=10
    ):

        self.ensure_fitted()

        if top_n <= 0:

            raise ValueError(
                "top_n must be positive"
            )

        if not 0 <= job_index < self.job_matrix.shape[0]:

            raise IndexError(
                "Invalid job index"
            )

        query_indices = self.get_query_indices(
            candidate_text
        )

        contributions = []

        for term_index in query_indices:

            start = self.job_matrix.indptr[
                term_index
            ]

            end = self.job_matrix.indptr[
                term_index + 1
            ]

            indices = self.job_matrix.indices[
                start:end
            ]

            position = np.searchsorted(
                indices,
                job_index
            )

            if (
                position >= len(indices)
                or indices[position] != job_index
            ):

                continue

            contribution = float(
                self.job_matrix.data[
                    start + position
                ]
            )

            contributions.append(
                BM25TermContribution(
                    term=str(
                        self.feature_names[
                            term_index
                        ]
                    ),
                    contribution=contribution
                )
            )

        contributions.sort(
            key=lambda item: (
                -item.contribution,
                item.term
            )
        )

        return (
            len(contributions),
            contributions[:top_n]
        )

    def rank(
        self,
        candidate_text,
        top_k=10,
        top_terms=10
    ):

        if top_k <= 0 or top_terms <= 0:

            raise ValueError(
                "top_k and top_terms must be positive"
            )

        scores = self.calculate_scores(
            candidate_text
        )

        positive_indices = np.flatnonzero(
            scores > 0
        )

        if len(positive_indices) == 0:

            return []

        # Deterministic sorting by score
        # and document index.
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

            shared_count, contributions = (
                self.explain_match(
                    candidate_text,
                    index,
                    top_n=top_terms
                )
            )

            results.append(
                BM25Match(
                    job_id=metadata.get("job_id"),

                    job_title=metadata.get(
                        "job_title", ""
                    ),

                    company=metadata.get("company"),

                    language=metadata.get(
                        "language", "unknown"
                    ),

                    bm25_score=float(scores[index]),

                    rank=rank,

                    shared_term_count=shared_count,

                    top_terms=contributions
                )
            )

        return results

    def get_statistics(self):

        self.ensure_fitted()

        matrix = self.job_matrix

        rows, columns = matrix.shape

        memory_bytes = (
            matrix.data.nbytes
            + matrix.indices.nbytes
            + matrix.indptr.nbytes
        )

        density = (
            matrix.nnz / (rows * columns)
            if rows and columns
            else 0.0
        )

        return {
            "document_count": rows,

            "vocabulary_size": columns,

            "non_zero_values": int(matrix.nnz),

            "zero_vector_documents": int(
                np.sum(
                    matrix.getnnz(axis=1) == 0
                )
            ),

            "average_document_length": round(
                self.average_document_length,
                4
            ),

            "minimum_document_length": int(
                self.document_lengths.min()
            ),

            "maximum_document_length": int(
                self.document_lengths.max()
            ),

            "density": float(density),

            "sparsity": float(1 - density),

            "matrix_memory_mb": round(
                memory_bytes / 1024**2,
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

        matrix_path = (
            directory / "bm25_matrix.npz"
        )

        lengths_path = (
            directory / "document_lengths.npy"
        )

        metadata_path = (
            directory / "job_metadata.json"
        )

        vocabulary_path.write_text(
            json.dumps(
                {
                    term: int(index)
                    for term, index
                    in self.vocabulary.items()
                },
                ensure_ascii=False
            ),
            encoding="utf-8"
        )

        sparse.save_npz(
            matrix_path,
            self.job_matrix,
            compressed=True
        )

        np.save(
            lengths_path,
            self.document_lengths,
            allow_pickle=False
        )

        metadata_path.write_text(
            json.dumps(
                self.job_metadata,
                ensure_ascii=False
            ),
            encoding="utf-8"
        )

        manifest = {
            "index_version": self.INDEX_VERSION,

            "sklearn_version": sklearn.__version__,

            "config": asdict(self.config),

            "average_document_length":
                self.average_document_length,

            "statistics": self.get_statistics(),

            "files": {
                path.name: file_sha256(path)
                for path in [
                    vocabulary_path,
                    matrix_path,
                    lengths_path,
                    metadata_path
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
                "Unsupported BM25 index version"
            )

        if (
            manifest["sklearn_version"]
            != sklearn.__version__
        ):

            raise ValueError(
                "scikit-learn version mismatch. "
                "Rebuild the BM25 index."
            )

        expected_files = {
            "vocabulary.json",
            "bm25_matrix.npz",
            "document_lengths.npy",
            "job_metadata.json"
        }

        if set(manifest["files"]) != expected_files:

            raise ValueError(
                "Invalid BM25 index manifest"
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

        config = manifest["config"]

        config["ngram_range"] = tuple(
            config["ngram_range"]
        )

        matcher = cls(
            config=BM25Config(**config)
        )

        matcher.vocabulary = json.loads(
            (
                directory / "vocabulary.json"
            ).read_text(
                encoding="utf-8"
            )
        )

        matcher.job_matrix = sparse.load_npz(
            directory / "bm25_matrix.npz"
        ).tocsc()

        matcher.job_matrix.sort_indices()

        matcher.document_lengths = np.load(
            directory / "document_lengths.npy",
            allow_pickle=False
        )

        matcher.job_metadata = json.loads(
            (
                directory / "job_metadata.json"
            ).read_text(
                encoding="utf-8"
            )
        )

        matcher.average_document_length = float(
            manifest["average_document_length"]
        )

        rows, columns = matcher.job_matrix.shape

        if rows != len(matcher.job_metadata):

            raise ValueError(
                "Index metadata mismatch"
            )

        if matcher.document_lengths.shape != (rows,):

            raise ValueError(
                "Document lengths mismatch"
            )

        if columns != len(matcher.vocabulary):

            raise ValueError(
                "Index vocabulary mismatch"
            )

        if set(matcher.vocabulary.values()) != set(
            range(columns)
        ):

            raise ValueError(
                "Invalid vocabulary indices"
            )

        matcher.feature_names = np.empty(
            columns,
            dtype=object
        )

        for term, index in (
            matcher.vocabulary.items()
        ):

            matcher.feature_names[index] = term

        return matcher
