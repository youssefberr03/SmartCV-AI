
from dataclasses import dataclass, asdict, field
from enum import Enum


class SectionType(str, Enum):
    UNKNOWN = "unknown"
    SUMMARY = "summary"
    EXPERIENCE = "experience"
    EDUCATION = "education"
    SKILLS = "skills"
    LANGUAGES = "languages"
    CERTIFICATIONS = "certifications"
    PROJECTS = "projects"
    INTERESTS = "interests"
    CONTACT = "contact"
    AWARDS = "awards"
    PUBLICATIONS = "publications"
    VOLUNTEERING = "volunteering"
    REFERENCES = "references"
    ADDITIONAL_INFORMATION = "additional_information"
    AFFILIATIONS = "affiliations"


@dataclass
class ResumeSection:
    section_type: SectionType
    heading: str | None
    content: str

    start_char: int
    end_char: int
    content_start_char: int

    start_line: int
    end_line: int

    def to_dict(self):
        result = asdict(self)
        result["section_type"] = self.section_type.value
        return result


@dataclass
class SectionDetectionResult:
    language: str
    character_count: int
    line_count: int

    sections: list[ResumeSection] = field(
        default_factory=list
    )

    @property
    def section_count(self):
        return len(self.sections)

    @property
    def detected_section_count(self):
        return sum(
            section.section_type != SectionType.UNKNOWN
            for section in self.sections
        )

    @property
    def detected_section_types(self):
        return list(dict.fromkeys(
            section.section_type.value
            for section in self.sections
            if section.section_type != SectionType.UNKNOWN
        ))

    @property
    def empty_section_count(self):
        return sum(
            section.section_type != SectionType.UNKNOWN
            and not section.content.strip()
            for section in self.sections
        )

    @property
    def classified_character_count(self):
        return sum(
            section.end_char - section.start_char
            for section in self.sections
            if section.section_type != SectionType.UNKNOWN
        )

    @property
    def unknown_character_count(self):
        return (
            self.character_count
            - self.classified_character_count
        )

    @property
    def section_coverage(self):
        if self.character_count == 0:
            return 0.0

        return (
            self.classified_character_count
            / self.character_count
        )

    def get_sections(self, section_type):
        return [
            section
            for section in self.sections
            if section.section_type == section_type
        ]

    def to_dict(self):
        return {
            "language": self.language,
            "character_count": self.character_count,
            "line_count": self.line_count,
            "section_count": self.section_count,
            "detected_section_count":
                self.detected_section_count,
            "detected_section_types":
                self.detected_section_types,
            "empty_section_count":
                self.empty_section_count,
            "classified_character_count":
                self.classified_character_count,
            "unknown_character_count":
                self.unknown_character_count,
            "section_coverage":
                self.section_coverage,
            "sections": [
                section.to_dict()
                for section in self.sections
            ]
        }
