
from dataclasses import dataclass, field, asdict


@dataclass
class JobSection:

    section_type: str
    heading: str | None
    content: str
    start_char: int
    end_char: int


@dataclass
class ExperienceRequirement:

    minimum_years: float
    maximum_years: float | None = None
    requirement_type: str = "unspecified"
    raw_text: str = ""


@dataclass
class JobProfile:

    job_title: str = ""

    company: str | None = None

    language: str = "unknown"

    required_skills: list[dict] = field(
        default_factory=list
    )

    preferred_skills: list[dict] = field(
        default_factory=list
    )

    unspecified_skills: list[dict] = field(
        default_factory=list
    )

    conflicting_skills: list[dict] = field(
        default_factory=list
    )

    experience_requirements: list[
        ExperienceRequirement
    ] = field(default_factory=list)

    minimum_experience_years: float | None = None

    education_requirements: list[str] = field(
        default_factory=list
    )

    language_requirements: list[str] = field(
        default_factory=list
    )

    responsibilities: list[str] = field(
        default_factory=list
    )

    qualifications: list[str] = field(
        default_factory=list
    )

    benefits: list[str] = field(
        default_factory=list
    )

    detected_sections: list[str] = field(
        default_factory=list
    )

    warnings: list[str] = field(
        default_factory=list
    )

    @property
    def skill_count(self):

        return (
            len(self.required_skills)
            + len(self.preferred_skills)
            + len(self.unspecified_skills)
            + len(self.conflicting_skills)
        )

    def to_dict(self):

        result = asdict(self)

        result["skill_count"] = self.skill_count

        result["required_skill_count"] = len(
            self.required_skills
        )

        result["preferred_skill_count"] = len(
            self.preferred_skills
        )

        result["unspecified_skill_count"] = len(
            self.unspecified_skills
        )

        return result
