
from dataclasses import dataclass, field, asdict


@dataclass(frozen=True)
class TransformerConfig:

    model_name: str = (
        "sentence-transformers/"
        "paraphrase-multilingual-MiniLM-L12-v2"
    )

    chunk_size: int = 110

    chunk_overlap: int = 20

    batch_size: int = 32

    device: str = "cpu"


@dataclass
class PassageMatch:

    candidate_passage: str

    job_passage: str

    similarity: float


@dataclass
class TransformerMatch:

    job_id: str | None

    job_title: str

    company: str | None

    language: str

    cosine_score: float

    rank: int = 0

    job_index: int = -1

    passage_matches: list[PassageMatch] = field(
        default_factory=list
    )

    def to_dict(self):

        return asdict(self)
