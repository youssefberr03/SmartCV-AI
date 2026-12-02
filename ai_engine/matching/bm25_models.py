
from dataclasses import dataclass, field, asdict


@dataclass(frozen=True)
class BM25Config:

    k1: float = 1.5
    b: float = 0.75

    max_features: int = 100_000
    min_df: int = 2
    max_df: float = 0.95

    ngram_range: tuple[int, int] = (1, 1)


@dataclass
class BM25TermContribution:

    term: str
    contribution: float


@dataclass
class BM25Match:

    job_id: str | None
    job_title: str
    company: str | None
    language: str

    bm25_score: float

    rank: int = 0
    shared_term_count: int = 0

    top_terms: list[BM25TermContribution] = field(
        default_factory=list
    )

    def to_dict(self):

        return asdict(self)
