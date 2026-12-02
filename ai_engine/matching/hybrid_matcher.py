
import json
import math
import hashlib
import time

from pathlib import Path
from collections import defaultdict

import numpy as np

from .hybrid_models import (
    HybridConfig,
    HybridMatch
)

from .vector_store import VectorStore
from .jaccard_matcher import JaccardMatcher
from .tfidf_matcher import TfidfMatcher
from .bm25_matcher import BM25Matcher
from .word2vec_matcher import Word2VecMatcher
from .transformer_matcher import TransformerMatcher


ROOT_DIR = Path(__file__).resolve().parents[2]

INDEX_DIR = (
    ROOT_DIR / "data/processed/indexes"
)


def weighted_rrf(
    rankings,
    weights,
    constant=60
):

    if constant <= 0:

        raise ValueError(
            "RRF constant must be positive"
        )

    if any(
        not math.isfinite(w) or w < 0
        for w in weights.values()
    ):

        raise ValueError(
            "Invalid algorithm weights"
        )

    active = {
        name: weights.get(name, 0)
        for name in rankings
        if weights.get(name, 0) > 0
    }

    total_weight = sum(active.values())

    if total_weight <= 0:

        raise ValueError(
            "No active algorithm weights"
        )

    scores = defaultdict(float)

    for algorithm, ranking in rankings.items():

        weight = active.get(
            algorithm, 0
        ) / total_weight

        if weight == 0:
            continue

        seen = set()

        for rank, identifier in enumerate(
            ranking,
            start=1
        ):

            if identifier in seen:
                continue

            seen.add(identifier)

            scores[identifier] += (
                weight / (constant + rank)
            )

    return sorted(
        scores.items(),
        key=lambda item: (
            -item[1],
            str(item[0])
        )
    )


class HybridMatcher:

    def __init__(
        self,
        config=None,
        device="cpu",
        use_qdrant=True
    ):

        self.config = config or HybridConfig()

        if self.config.retrieval_k <= 0:

            raise ValueError(
                "Invalid retrieval depth"
            )

        self.device = device

        self.use_qdrant = use_qdrant

        self.last_statistics = {}

        print("Loading TF-IDF...")
        self.tfidf = TfidfMatcher.load(
            INDEX_DIR / "tfidf"
        )

        print("Loading BM25...")
        self.bm25 = BM25Matcher.load(
            INDEX_DIR / "bm25"
        )

        print("Loading Word2Vec...")
        self.word2vec = Word2VecMatcher.load(
            INDEX_DIR / "word2vec"
        )

        print("Loading Sentence Transformer...")
        self.transformer = TransformerMatcher.load(
            INDEX_DIR / "transformer",
            device=device
        )

        self.jaccard = JaccardMatcher()

        self.metadata = {}

        self.vector_store = None

        if use_qdrant:

            self.vector_store = VectorStore()

            if not self.vector_store.collection_exists():

                raise RuntimeError(
                    "Qdrant collection not found"
                )

            if self.vector_store.count() != len(
                self.transformer.job_metadata
            ):

                raise RuntimeError(
                    "Qdrant index size mismatch"
                )

            manifest = json.loads(
                (
                    INDEX_DIR
                    / "transformer/manifest.json"
                ).read_text(
                    encoding="utf-8"
                )
            )

            expected_fingerprint = hashlib.sha256(
                json.dumps(
                    manifest["files"],
                    sort_keys=True
                ).encode("utf-8")
            ).hexdigest()

            points, _ = self.vector_store.client.scroll(
                collection_name=(
                    self.vector_store.collection_name
                ),
                limit=1,
                with_payload=True,
                with_vectors=False
            )

            if (
                not points
                or points[0].payload.get(
                    "index_fingerprint"
                ) != expected_fingerprint
            ):

                raise RuntimeError(
                    "Qdrant index version mismatch"
                )

        for engine in (
            self.tfidf,
            self.bm25,
            self.word2vec,
            self.transformer
        ):

            for job in engine.job_metadata:

                identifier = self.job_key(
                    job["source_path"]
                )

                self.metadata[identifier] = job

    @staticmethod
    def job_key(source_path):

        root = ROOT_DIR.resolve()

        path = (
            ROOT_DIR / source_path
        ).resolve()

        if not path.is_relative_to(root):

            raise ValueError(
                "Invalid job source path"
            )

        return path.relative_to(root).as_posix()

    @staticmethod
    def rank_array(
        scores,
        metadata,
        top_k
    ):

        scores = np.asarray(scores)

        if scores.shape != (len(metadata),):

            raise ValueError(
                "Score dimensions mismatch"
            )

        if not np.all(np.isfinite(scores)):

            raise ValueError(
                "Invalid scores"
            )

        indices = np.flatnonzero(
            scores > 0
        )

        order = np.lexsort(
            (
                indices,
                -scores[indices]
            )
        )

        selected = indices[order[:top_k]]

        ranking = []

        score_map = {}

        for index in selected:

            index = int(index)

            identifier = HybridMatcher.job_key(
                metadata[index]["source_path"]
            )

            ranking.append(identifier)

            score_map[identifier] = float(
                scores[index]
            )

        return ranking, score_map

    def retrieve(
        self,
        candidate_text
    ):

        depth = self.config.retrieval_k

        rankings = {}

        algorithm_scores = {}

        tfidf_vector = (
            self.tfidf.transform_candidate(
                candidate_text
            )
        )

        scores = self.tfidf.calculate_scores(
            tfidf_vector
        )

        (
            rankings["tfidf"],
            algorithm_scores["tfidf"]
        ) = self.rank_array(
            scores,
            self.tfidf.job_metadata,
            depth
        )

        scores = self.bm25.calculate_scores(
            candidate_text
        )

        (
            rankings["bm25"],
            algorithm_scores["bm25"]
        ) = self.rank_array(
            scores,
            self.bm25.job_metadata,
            depth
        )

        scores = self.word2vec.calculate_scores(
            candidate_text
        )

        (
            rankings["word2vec"],
            algorithm_scores["word2vec"]
        ) = self.rank_array(
            scores,
            self.word2vec.job_metadata,
            depth
        )

        if self.use_qdrant:

            candidate_vector = (
                self.transformer.embed_text(
                    candidate_text
                )
            )

            hits = self.vector_store.search(
                candidate_vector,
                top_k=depth
            )

            hits = [
                hit for hit in hits
                if hit["score"] > 0
            ]

            rankings["transformer"] = [
                self.job_key(hit["source_path"])
                for hit in hits
            ]

            algorithm_scores["transformer"] = {
                self.job_key(hit["source_path"]):
                    hit["score"]
                for hit in hits
            }

        else:

            scores = (
                self.transformer.calculate_scores(
                    candidate_text
                )
            )

            (
                rankings["transformer"],
                algorithm_scores["transformer"]
            ) = self.rank_array(
                scores,
                self.transformer.job_metadata,
                depth
            )

        return rankings, algorithm_scores

    def load_job(self, identifier):

        path = (
            ROOT_DIR / identifier
        ).resolve()

        if not path.is_relative_to(
            ROOT_DIR.resolve()
        ):

            raise ValueError(
                "Invalid job path"
            )

        return json.loads(
            path.read_text(
                encoding="utf-8"
            )
        )

    def rank(
        self,
        candidate_text,
        candidate_profile,
        top_k=10
    ):

        if top_k <= 0:

            raise ValueError(
                "Invalid top_k"
            )

        if not candidate_text.strip():

            return []

        start_time = time.perf_counter()

        rankings, score_maps = (
            self.retrieve(candidate_text)
        )

        pool = sorted({
            identifier
            for ranking in rankings.values()
            for identifier in ranking
        })

        retrieval_time = (
            time.perf_counter() - start_time
        )

        jaccard_results = {}

        job_documents = {}

        skill_scores = {}

        rerank_start = time.perf_counter()

        for identifier in pool:

            job = self.load_job(identifier)

            result = self.jaccard.match(
                candidate_profile,
                job
            )

            job_documents[identifier] = job

            jaccard_results[identifier] = result

            if (
                result.weighted_coverage_score
                is not None
                and result.weighted_coverage_score > 0
            ):

                skill_scores[identifier] = (
                    result.weighted_coverage_score
                )

        rankings["jaccard"] = sorted(
            skill_scores,
            key=lambda identifier: (
                -skill_scores[identifier],
                identifier
            )
        )[:self.config.retrieval_k]

        score_maps["jaccard"] = skill_scores

        fused = weighted_rrf(
            rankings,

            self.config.get_weights(),

            constant=self.config.rrf_constant
        )

        rank_maps = {
            algorithm: {
                identifier: rank
                for rank, identifier in enumerate(
                    ranking,
                    start=1
                )
            }
            for algorithm, ranking in rankings.items()
        }

        results = []

        for rank, (identifier, score) in enumerate(
            fused[:top_k],
            start=1
        ):

            job = job_documents[identifier]

            skill_match = jaccard_results[
                identifier
            ]

            results.append(
                HybridMatch(
                    job_id=job.get("job_id"),

                    job_title=job.get(
                        "job_title", ""
                    ),

                    company=job.get("company"),

                    source_path=identifier,

                    hybrid_score=float(score),

                    rank=rank,

                    algorithm_ranks={
                        algorithm: ranks[identifier]
                        for algorithm, ranks in rank_maps.items()
                        if identifier in ranks
                    },

                    algorithm_scores={
                        algorithm: scores[identifier]
                        for algorithm, scores in score_maps.items()
                        if identifier in scores
                    },

                    matched_skills=(
                        skill_match.matched_skills
                    ),

                    missing_required_skills=(
                        skill_match.missing_required_skills
                    ),

                    missing_preferred_skills=(
                        skill_match.missing_preferred_skills
                    ),

                    required_coverage=(
                        skill_match.required_coverage
                    ),

                    weighted_coverage=(
                        skill_match.weighted_coverage_score
                    ),

                    minimum_experience_years=job.get(
                        "minimum_experience_years"
                    )
                )
            )

        self.last_statistics = {
            "retrieved_jobs": len(pool),

            "returned_jobs": len(results),

            "retrieval_time_s": round(
                retrieval_time, 4
            ),

            "reranking_time_s": round(
                time.perf_counter() - rerank_start,
                4
            ),

            "total_time_s": round(
                time.perf_counter() - start_time,
                4
            )
        }

        return results
