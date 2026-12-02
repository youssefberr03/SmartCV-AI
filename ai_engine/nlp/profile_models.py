
from dataclasses import dataclass, field, asdict


@dataclass
class DateRange:
    start_date: str
    end_date: str | None
    is_current: bool
    duration_months: int | None
    raw_text: str
    start_precision: str = "month"
    end_precision: str = "month"


@dataclass
class ProfessionalExperience:
    job_title: str | None = None
    company: str | None = None
    date_range: DateRange | None = None
    description: str = ""
    raw_text: str = ""


@dataclass
class Education:
    degree: str | None = None
    field: str | None = None
    institution: str | None = None
    graduation_year: int | None = None
    raw_text: str = ""


@dataclass
class LanguageSkill:
    language: str
    level: str | None = None


@dataclass
class CandidateProfile:
    language: str

    professional_summary: str = ""

    experiences: list[ProfessionalExperience] = field(
        default_factory=list
    )

    education: list[Education] = field(
        default_factory=list
    )

    languages: list[LanguageSkill] = field(
        default_factory=list
    )

    certifications: list[str] = field(
        default_factory=list
    )

    projects: list[str] = field(
        default_factory=list
    )

    skills: list[dict] = field(
        default_factory=list
    )

    negated_skills: list[dict] = field(
        default_factory=list
    )

    learning_skills: list[dict] = field(
        default_factory=list
    )

    interest_skills: list[dict] = field(
        default_factory=list
    )

    conflicting_skills: list[dict] = field(
        default_factory=list
    )

    total_experience_months: int | None = None

    detected_sections: list[str] = field(
        default_factory=list
    )

    warnings: list[str] = field(
        default_factory=list
    )

    @property
    def total_experience_years(self):
        if self.total_experience_months is None:
            return None

        return round(
            self.total_experience_months / 12,
            2
        )

    def to_dict(self):
        result = asdict(self)

        result["total_experience_years"] = (
            self.total_experience_years
        )

        result["experience_count"] = len(
            self.experiences
        )

        result["education_count"] = len(
            self.education
        )

        result["skill_count"] = len(
            self.skills
        )

        return result
