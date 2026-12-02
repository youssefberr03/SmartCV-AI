
from dataclasses import dataclass, field, asdict


@dataclass(frozen=True)
class TfidfConfig:

    max_features: int = 100_000

    min_df: int = 2

    max_df: float = 0.95

    ngram_range: tuple[int, int] = (1, 2)

    sublinear_tf: bool = True


@dataclass
class TermContribution:

    term: str

    candidate_weight: float

    job_weight: float

    contribution: float


@dataclass
class TfidfMatch:

    job_id: str | None

    job_title: str

    company: str | None

    language: str

    cosine_score: float

    rank: int = 0

    shared_term_count: int = 0

    top_terms: list[TermContribution] = field(
        default_factory=list
    )

    def to_dict(self):

        return asdict(self)
