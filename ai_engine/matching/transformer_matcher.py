
import json
import math

from pathlib import Path
from dataclasses import asdict, replace

import numpy as np
import sentence_transformers

from sentence_transformers import (
    SentenceTransformer
)

from .tfidf_matcher import file_sha256

from .transformer_models import (
    TransformerConfig,
    TransformerMatch,
    PassageMatch
)


class TransformerMatcher:

    INDEX_VERSION = 1

    def __init__(
        self,
        config=None,
        model=None,
        local_model_path=None
    ):

        self.config = (
            config if config is not None
            else TransformerConfig()
        )

        self.validate_config()

        if model is not None:

            self.model = model

        else:

            model_source = (
                str(local_model_path)
                if local_model_path is not None
                else self.config.model_name
            )

            self.model = SentenceTransformer(
                model_source,
                device=self.config.device,
                trust_remote_code=False,
                local_files_only=(
                    local_model_path is not None
                )
            )

        self.tokenizer = self.model.tokenizer

        self.vector_size = int(
            self.model.get_sentence_embedding_dimension()
        )

        special_tokens = (
            self.tokenizer
            .num_special_tokens_to_add(
                pair=False
            )
        )

        maximum_payload = (
            self.model.max_seq_length
            - special_tokens
        )

        if self.config.chunk_size > maximum_payload:

            raise ValueError(
                "Chunk size exceeds model token limit"
            )

        self.job_vectors = None

        self.job_metadata = []

    def validate_config(self):

        if self.config.chunk_size <= 0:

            raise ValueError(
                "chunk_size must be positive"
            )

        if not (
            0 <= self.config.chunk_overlap
            < self.config.chunk_size
        ):

            raise ValueError(
                "Invalid chunk overlap"
            )

        if self.config.batch_size <= 0:

            raise ValueError(
                "batch_size must be positive"
            )

    @staticmethod
    def normalize_vector(vector):

        vector = np.asarray(
            vector,
            dtype=np.float32
        )

        norm = np.linalg.norm(vector)

        if norm == 0:

            return np.zeros_like(vector)

        return vector / norm

    def split_text(self, text):

        if not isinstance(text, str):

            raise TypeError(
                "Text must be a string"
            )

        if not text.strip():

            return []

        token_ids = self.tokenizer.encode(
            text,
            add_special_tokens=False,
            truncation=False,
            verbose=False
        )

        if not token_ids:

            return []

        size = self.config.chunk_size

        overlap = self.config.chunk_overlap

        step = size - overlap

        chunks = []

        start = 0

        while start < len(token_ids):

            end = min(
                start + size,
                len(token_ids)
            )

            chunk_ids = token_ids[start:end]

            chunk_text = self.tokenizer.decode(
                chunk_ids,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False
            ).strip()

            # Decode/encode may alter token boundaries.
            # Ensure the resulting passage still fits.
            if chunk_text:

                encoded_length = len(
                    self.tokenizer.encode(
                        chunk_text,
                        add_special_tokens=True,
                        truncation=False,
                        verbose=False
                    )
                )

                if (
                    encoded_length
                    > self.model.max_seq_length
                ):

                    raise ValueError(
                        "Decoded chunk exceeds "
                        "model token limit"
                    )

                chunks.append(chunk_text)

            if end == len(token_ids):

                break

            start += step

        return chunks

    def encode_passages(self, passages):

        if not passages:

            return np.empty(
                (0, self.vector_size),
                dtype=np.float32
            )

        vectors = self.model.encode(
            passages,
            batch_size=self.config.batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False
        )

        vectors = np.asarray(
            vectors,
            dtype=np.float32
        )

        expected_shape = (
            len(passages),
            self.vector_size
        )

        if vectors.shape != expected_shape:

            raise ValueError(
                "Invalid embedding dimensions"
            )

        if not np.all(np.isfinite(vectors)):

            raise ValueError(
                "Non-finite embeddings detected"
            )

        return vectors

    def aggregate_passages(self, vectors):

        if len(vectors) == 0:

            return np.zeros(
                self.vector_size,
                dtype=np.float32
            )

        mean_vector = vectors.mean(
            axis=0
        )

        return self.normalize_vector(
            mean_vector
        )

    def embed_text(self, text):

        passages = self.split_text(text)

        vectors = self.encode_passages(
            passages
        )

        return self.aggregate_passages(
            vectors
        )

    def embed_documents(self, documents):

        if not documents:

            return np.empty(
                (0, self.vector_size),
                dtype=np.float32
            )

        all_passages = []

        document_ranges = []

        for document in documents:

            start = len(all_passages)

            chunks = self.split_text(
                document
            )

            all_passages.extend(chunks)

            end = len(all_passages)

            document_ranges.append(
                (start, end)
            )

        passage_vectors = (
            self.encode_passages(
                all_passages
            )
        )

        vectors = np.zeros(
            (
                len(documents),
                self.vector_size
            ),
            dtype=np.float32
        )

        for index, (start, end) in enumerate(
            document_ranges
        ):

            vectors[index] = (
                self.aggregate_passages(
                    passage_vectors[start:end]
                )
            )

        return vectors

    def set_index(self, vectors, metadata):

        if vectors.shape != (
            len(metadata),
            self.vector_size
        ):

            raise ValueError(
                "Vectors and metadata mismatch"
            )

        if vectors.dtype != np.float32:

            raise ValueError(
                "Expected float32 document vectors"
            )

        self.job_vectors = vectors

        self.job_metadata = list(metadata)

    def ensure_fitted(self):

        if self.job_vectors is None:

            raise RuntimeError(
                "Transformer index has not been built"
            )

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

    def rank(
        self,
        candidate_text,
        top_k=10
    ):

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
                TransformerMatch(
                    job_id=metadata.get("job_id"),

                    job_title=metadata.get(
                        "job_title", ""
                    ),

                    company=metadata.get(
                        "company"
                    ),

                    language=metadata.get(
                        "language",
                        "unknown"
                    ),

                    cosine_score=float(
                        scores[index]
                    ),

                    rank=rank,

                    job_index=index
                )
            )

        return results

    def explain_match(
        self,
        candidate_text,
        job_text,
        top_n=3,
        min_similarity=0.3
    ):

        if top_n <= 0:

            raise ValueError(
                "top_n must be positive"
            )

        if not -1 <= min_similarity <= 1:

            raise ValueError(
                "Invalid similarity threshold"
            )

        candidate_chunks = (
            self.split_text(
                candidate_text
            )
        )

        job_chunks = (
            self.split_text(
                job_text
            )
        )

        if not candidate_chunks or not job_chunks:

            return []

        candidate_vectors = (
            self.encode_passages(
                candidate_chunks
            )
        )

        job_vectors = (
            self.encode_passages(
                job_chunks
            )
        )

        scores = np.clip(
            candidate_vectors
            @ job_vectors.T,
            -1.0,
            1.0
        )

        matches = []

        for i, candidate_passage in enumerate(
            candidate_chunks
        ):

            for j, job_passage in enumerate(
                job_chunks
            ):

                score = float(
                    scores[i, j]
                )

                if score < min_similarity:

                    continue

                matches.append(
                    PassageMatch(
                        candidate_passage=(
                            candidate_passage
                        ),

                        job_passage=job_passage,

                        similarity=score
                    )
                )

        matches.sort(
            key=lambda item: (
                -item.similarity,
                item.candidate_passage,
                item.job_passage
            )
        )

        # Avoid repeating the same candidate
        # or job passage in the explanations.
        used_candidate = set()

        used_job = set()

        selected = []

        for match in matches:

            if (
                match.candidate_passage
                in used_candidate
                or match.job_passage
                in used_job
            ):

                continue

            selected.append(match)

            used_candidate.add(
                match.candidate_passage
            )

            used_job.add(
                match.job_passage
            )

            if len(selected) >= top_n:

                break

        return selected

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

            "vector_size":
                self.vector_size,

            "zero_vector_documents": int(
                np.sum(norms == 0)
            ),

            "job_vectors_memory_mb": round(
                self.job_vectors.nbytes / 1024**2,
                2
            )
        }

    def save(
        self,
        directory,
        save_vectors=True
    ):

        self.ensure_fitted()

        directory = Path(directory)

        directory.mkdir(
            parents=True,
            exist_ok=True
        )

        model_dir = directory / "model"

        print("Saving local Transformer model...")

        self.model.save(
            str(model_dir),
            safe_serialization=True
        )

        vectors_path = (
            directory / "job_vectors.npy"
        )

        metadata_path = (
            directory / "job_metadata.json"
        )

        if save_vectors:

            np.save(
                vectors_path,
                self.job_vectors,
                allow_pickle=False
            )

        else:

            if not vectors_path.is_file():

                raise FileNotFoundError(
                    "Document vectors not found"
                )

        metadata_path.write_text(
            json.dumps(
                self.job_metadata,
                ensure_ascii=False
            ),
            encoding="utf-8"
        )

        files = [
            vectors_path,
            metadata_path
        ]

        files.extend(
            sorted(
                path
                for path in model_dir.rglob("*")
                if path.is_file()
            )
        )

        manifest = {
            "index_version":
                self.INDEX_VERSION,

            "sentence_transformers_version":
                sentence_transformers.__version__,

            "config": asdict(self.config),

            "statistics": self.get_statistics(),

            "files": {
                path.relative_to(directory)
                    .as_posix(): file_sha256(path)
                for path in files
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
    def load(
        cls,
        directory,
        device="cpu"
    ):

        directory = Path(directory).resolve()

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
                "Unsupported Transformer index"
            )

        required_files = {
            "job_vectors.npy",
            "job_metadata.json"
        }

        if not required_files.issubset(
            manifest["files"]
        ):

            raise ValueError(
                "Invalid index manifest"
            )

        for filename, expected_hash in (
            manifest["files"].items()
        ):

            path = (
                directory / filename
            ).resolve()

            if not path.is_relative_to(
                directory
            ):

                raise ValueError(
                    "Invalid manifest path"
                )

            if file_sha256(path) != expected_hash:

                raise ValueError(
                    f"Corrupted index file: {filename}"
                )

        config = TransformerConfig(
            **manifest["config"]
        )

        config = replace(
            config,
            device=device
        )

        matcher = cls(
            config=config,
            local_model_path=(
                directory / "model"
            )
        )

        vectors = np.load(
            directory / "job_vectors.npy",
            allow_pickle=False,
            mmap_mode="r"
        )

        metadata = json.loads(
            (
                directory / "job_metadata.json"
            ).read_text(
                encoding="utf-8"
            )
        )

        matcher.set_index(
            vectors,
            metadata
        )

        return matcher
