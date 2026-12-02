
import json
import re
import hashlib

from pathlib import Path
from dataclasses import asdict

import joblib
import numpy as np
import scipy.sparse as sparse
import sklearn

from sklearn.feature_extraction.text import (
    TfidfVectorizer,
    ENGLISH_STOP_WORDS
)

from sklearn.metrics.pairwise import (
    cosine_similarity
)

from .tfidf_models import (
    TfidfConfig,
    TfidfMatch,
    TermContribution
)


TECHNICAL_TOKEN_PATTERN = re.compile(
    r"(?<!\w)c\+\+(?!\w)"
    r"|(?<!\w)c\#(?!\w)"
    r"|(?<!\w)asp\.net(?!\w)"
    r"|(?<!\w)\.net(?!\w)"
    r"|(?<!\w)ci/cd(?!\w)"
    r"|\b(?:node|react|vue|next)\.js\b"
    r"|\b[a-zA-ZÀ-ÖØ-öø-ÿ0-9]"
    r"[a-zA-ZÀ-ÖØ-öø-ÿ0-9_]*\b",
    re.IGNORECASE
)


FRENCH_STOP_WORDS = {
    "le", "la", "les", "un", "une", "des",
    "du", "de", "et", "ou", "en", "à",
    "au", "aux", "dans", "pour", "par",
    "sur", "avec", "ce", "ces", "cette",
    "qui", "que", "dont", "est", "sont",
    "être", "avoir", "nous", "vous", "ils",
    "elles", "il", "elle", "se", "sa",
    "son", "ses", "leur", "leurs"
}


def technical_tokenize(text):

    return [
        match.group(0).lower()
        for match in TECHNICAL_TOKEN_PATTERN.finditer(
            text
        )
    ]


def file_sha256(path):

    digest = hashlib.sha256()

    with Path(path).open("rb") as file:

        for block in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):

            digest.update(block)

    return digest.hexdigest()


class TfidfMatcher:

    INDEX_VERSION = 1

    def __init__(self, config=None):

        self.config = (
            config
            if config is not None
            else TfidfConfig()
        )

        stop_words = sorted(
            set(ENGLISH_STOP_WORDS)
            | FRENCH_STOP_WORDS
        )

        self.vectorizer = TfidfVectorizer(
            tokenizer=technical_tokenize,
            token_pattern=None,
            lowercase=True,
            stop_words=stop_words,
            max_features=self.config.max_features,
            min_df=self.config.min_df,
            max_df=self.config.max_df,
            ngram_range=self.config.ngram_range,
            sublinear_tf=self.config.sublinear_tf,
            use_idf=True,
            smooth_idf=True,
            norm="l2",
            dtype=np.float32
        )

        self.job_matrix = None
        self.job_metadata = []
        self.feature_names = None

    def fit(self, documents, metadata):

        if not documents:

            raise ValueError(
                "Cannot build an empty TF-IDF index"
            )

        if len(documents) != len(metadata):

            raise ValueError(
                "Documents and metadata must "
                "have the same length"
            )

        self.job_matrix = (
            self.vectorizer.fit_transform(
                documents
            ).tocsr()
        )

        self.job_metadata = list(metadata)

        self.feature_names = (
            self.vectorizer.get_feature_names_out()
        )

        return self.job_matrix

    def ensure_fitted(self):

        if (
            self.job_matrix is None
            or self.feature_names is None
        ):

            raise RuntimeError(
                "TF-IDF index has not been built"
            )

    def transform_candidate(self, text):

        self.ensure_fitted()

        if not isinstance(text, str):

            raise TypeError(
                "Candidate text must be a string"
            )

        return self.vectorizer.transform(
            [text]
        ).tocsr()

    def calculate_scores(self, candidate_vector):

        self.ensure_fitted()

        if candidate_vector.shape != (
            1,
            self.job_matrix.shape[1]
        ):

            raise ValueError(
                "Invalid candidate vector shape"
            )

        scores = cosine_similarity(
            candidate_vector,
            self.job_matrix
        ).ravel()

        return np.clip(
            scores,
            0.0,
            1.0
        )

    def explain_match(
        self,
        candidate_vector,
        job_index,
        top_n=10
    ):

        if top_n <= 0:

            raise ValueError(
                "top_n must be positive"
            )

        job_vector = self.job_matrix.getrow(
            job_index
        )

        contributions = (
            candidate_vector.multiply(
                job_vector
            ).tocoo()
        )

        contributions.eliminate_zeros()

        candidate_weights = dict(
            zip(
                candidate_vector.indices,
                candidate_vector.data
            )
        )

        job_weights = dict(
            zip(
                job_vector.indices,
                job_vector.data
            )
        )

        ordered = sorted(
            zip(
                contributions.col,
                contributions.data
            ),
            key=lambda item: (
                -float(item[1]),
                int(item[0])
            )
        )

        top_terms = []

        for column, contribution in ordered[:top_n]:

            top_terms.append(
                TermContribution(
                    term=str(
                        self.feature_names[column]
                    ),
                    candidate_weight=float(
                        candidate_weights[column]
                    ),
                    job_weight=float(
                        job_weights[column]
                    ),
                    contribution=float(
                        contribution
                    )
                )
            )

        return (
            len(ordered),
            top_terms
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

        candidate_vector = (
            self.transform_candidate(
                candidate_text
            )
        )

        if candidate_vector.nnz == 0:

            return []

        scores = self.calculate_scores(
            candidate_vector
        )

        positive_indices = np.flatnonzero(
            scores > 0
        )

        # Sort by score, then by document index
        # for deterministic tie-breaking.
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
                    candidate_vector,
                    index,
                    top_n=top_terms
                )
            )

            results.append(
                TfidfMatch(
                    job_id=metadata.get("job_id"),
                    job_title=metadata.get(
                        "job_title", ""
                    ),
                    company=metadata.get("company"),
                    language=metadata.get(
                        "language", "unknown"
                    ),
                    cosine_score=float(
                        scores[index]
                    ),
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

        total_cells = rows * columns

        density = (
            matrix.nnz / total_cells
            if total_cells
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

        vectorizer_path = (
            directory / "vectorizer.joblib"
        )

        matrix_path = (
            directory / "job_matrix.npz"
        )

        metadata_path = (
            directory / "job_metadata.json"
        )

        joblib.dump(
            self.vectorizer,
            vectorizer_path
        )

        sparse.save_npz(
            matrix_path,
            self.job_matrix,
            compressed=True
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
            "statistics": self.get_statistics(),
            "files": {
                path.name: file_sha256(path)
                for path in [
                    vectorizer_path,
                    matrix_path,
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
                "Unsupported TF-IDF index version"
            )

        if (
            manifest["sklearn_version"]
            != sklearn.__version__
        ):

            raise ValueError(
                "scikit-learn version mismatch. "
                "Rebuild the TF-IDF index."
            )

        expected_files = {
            "vectorizer.joblib",
            "job_matrix.npz",
            "job_metadata.json"
        }

        if set(manifest["files"]) != expected_files:

            raise ValueError(
                "Invalid index manifest"
            )

        for filename, expected_hash in (
            manifest["files"].items()
        ):

            actual_hash = file_sha256(
                directory / filename
            )

            if actual_hash != expected_hash:

                raise ValueError(
                    f"Corrupted index file: {filename}"
                )

        config = manifest["config"]

        config["ngram_range"] = tuple(
            config["ngram_range"]
        )

        matcher = cls(
            config=TfidfConfig(**config)
        )

        # Load only indexes generated locally.
        matcher.vectorizer = joblib.load(
            directory / "vectorizer.joblib"
        )

        matcher.job_matrix = sparse.load_npz(
            directory / "job_matrix.npz"
        ).tocsr()

        matcher.job_metadata = json.loads(
            (
                directory / "job_metadata.json"
            ).read_text(
                encoding="utf-8"
            )
        )

        matcher.feature_names = (
            matcher.vectorizer.get_feature_names_out()
        )

        if (
            matcher.job_matrix.shape[0]
            != len(matcher.job_metadata)
        ):

            raise ValueError(
                "Index metadata mismatch"
            )

        if (
            matcher.job_matrix.shape[1]
            != len(matcher.feature_names)
        ):

            raise ValueError(
                "Index vocabulary mismatch"
            )

        return matcher
