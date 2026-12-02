
from dataclasses import dataclass, field, asdict


@dataclass(frozen=True)
class Word2VecConfig:

    vector_size: int = 100

    window: int = 5

    min_count: int = 5

    epochs: int = 10

    workers: int = 4

    sg: int = 1

    negative: int = 5

    sample: float = 0.001

    seed: int = 42


@dataclass
class SemanticTermMatch:

    candidate_term: str

    job_term: str

    similarity: float


@dataclass
class Word2VecMatch:

    job_id: str | None

    job_title: str

    company: str | None

    language: str

    cosine_score: float

    rank: int = 0

    semantic_matches: list[SemanticTermMatch] = field(
        default_factory=list
    )

    def to_dict(self):

        return asdict(self)
