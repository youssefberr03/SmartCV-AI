
from dataclasses import dataclass, field, asdict


@dataclass(frozen=True)
class HybridConfig:

    tfidf_weight: float = 0.30

    bm25_weight: float = 0.30

    jaccard_weight: float = 0.25

    word2vec_weight: float = 0.05

    transformer_weight: float = 0.10

    retrieval_k: int = 200

    rrf_constant: int = 60

    def get_weights(self):

        return {
            "tfidf": self.tfidf_weight,
            "bm25": self.bm25_weight,
            "jaccard": self.jaccard_weight,
            "word2vec": self.word2vec_weight,
            "transformer": self.transformer_weight
        }


@dataclass
class HybridMatch:

    job_id: str | None

    job_title: str

    company: str | None

    source_path: str

    hybrid_score: float

    rank: int = 0

    algorithm_ranks: dict = field(
        default_factory=dict
    )

    algorithm_scores: dict = field(
        default_factory=dict
    )

    matched_skills: list = field(
        default_factory=list
    )

    missing_required_skills: list = field(
        default_factory=list
    )

    missing_preferred_skills: list = field(
        default_factory=list
    )

    required_coverage: float | None = None

    weighted_coverage: float | None = None

    minimum_experience_years: float | None = None

    recommendation: dict = field(
        default_factory=dict
    )

    def to_dict(self):

        return asdict(self)
