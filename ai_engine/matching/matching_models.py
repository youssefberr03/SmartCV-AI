
from dataclasses import dataclass, field, asdict


@dataclass(frozen=True)
class MatchingWeights:

    required: float = 3.0
    preferred: float = 2.0
    unspecified: float = 1.0
    candidate_only: float = 1.0


@dataclass
class MatchingResult:

    candidate_skill_count: int
    job_skill_count: int

    jaccard_score: float | None = None

    weighted_jaccard_score: float | None = None

    coverage_score: float | None = None

    weighted_coverage_score: float | None = None

    required_coverage: float | None = None

    preferred_coverage: float | None = None

    unspecified_coverage: float | None = None

    matched_skills: list[dict] = field(
        default_factory=list
    )

    missing_required_skills: list[dict] = field(
        default_factory=list
    )

    missing_preferred_skills: list[dict] = field(
        default_factory=list
    )

    missing_unspecified_skills: list[dict] = field(
        default_factory=list
    )

    additional_candidate_skills: list[dict] = field(
        default_factory=list
    )

    warnings: list[str] = field(
        default_factory=list
    )

    @property
    def matched_skill_count(self):

        return len(self.matched_skills)

    @property
    def missing_skill_count(self):

        return (
            len(self.missing_required_skills)
            + len(self.missing_preferred_skills)
            + len(self.missing_unspecified_skills)
        )

    def to_dict(self):

        result = asdict(self)

        result["matched_skill_count"] = (
            self.matched_skill_count
        )

        result["missing_skill_count"] = (
            self.missing_skill_count
        )

        return result
