
import re

from .job_models import JobSection
from .section_detector import SectionDetector


class JobSectionDetector:

    HEADINGS = {

        "overview": [
            "About the job",
            "Job description",
            "Job summary",
            "Overview",
            "Position summary",
            "About the role",
            "Description du poste",
            "Présentation du poste",
            "Résumé du poste"
        ],

        "company": [
            "About us",
            "About the company",
            "Company overview",
            "Company description",
            "Who we are",
            "Qui sommes-nous",
            "À propos de nous",
            "Présentation de l'entreprise"
        ],

        "required": [
            "Required skills",
            "Required qualifications",
            "Required experience",
            "Required competencies",
            "Mandatory requirements",
            "Minimum qualifications",
            "Minimum requirements",
            "Basic qualifications",
            "Must have",
            "Must-have skills",
            "Compétences requises",
            "Compétences obligatoires",
            "Qualifications requises",
            "Prérequis",
            "Exigences minimales"
        ],

        "preferred": [
            "Preferred skills",
            "Preferred qualifications",
            "Preferred experience",
            "Desired skills",
            "Desired qualifications",
            "Nice to have",
            "Nice-to-have skills",
            "Bonus points",
            "Additional skills",
            "Compétences souhaitées",
            "Compétences appréciées",
            "Compétences facultatives",
            "Atouts",
            "Un plus"
        ],

        "qualifications": [
            "Qualifications",
            "Requirements",
            "Job requirements",
            "Skills",
            "Technical skills",
            "Skills and experience",
            "What you bring",
            "What we are looking for",
            "What you'll need",
            "Education and experience",
            "Profil recherché",
            "Compétences",
            "Compétences techniques",
            "Qualifications",
            "Exigences"
        ],

        "responsibilities": [
            "Responsibilities",
            "Key responsibilities",
            "Job responsibilities",
            "Duties",
            "Essential duties",
            "Duties and responsibilities",
            "Roles and responsibilities",
            "What you will do",
            "What you'll do",
            "Missions",
            "Vos missions",
            "Principales missions",
            "Responsabilités",
            "Activités principales"
        ],

        "education": [
            "Education",
            "Educational requirements",
            "Academic qualifications",
            "Formation",
            "Diplômes",
            "Formation requise"
        ],

        "languages": [
            "Languages",
            "Language requirements",
            "Language skills",
            "Langues",
            "Langues requises",
            "Compétences linguistiques"
        ],

        "benefits": [
            "Benefits",
            "Compensation and benefits",
            "Perks",
            "What we offer",
            "Our offer",
            "Why join us",
            "Salary and benefits",
            "Avantages",
            "Rémunération et avantages",
            "Ce que nous offrons",
            "Pourquoi nous rejoindre"
        ],

        "application": [
            "How to apply",
            "Application process",
            "Apply now",
            "Comment postuler",
            "Processus de recrutement",
            "Candidature"
        ]
    }

    def __init__(self):

        self.heading_index = {}

        for section_type, headings in (
            self.HEADINGS.items()
        ):

            for heading in headings:

                normalized = self.normalize_heading(
                    heading
                )

                self.heading_index[normalized] = (
                    section_type
                )

    @staticmethod
    def normalize_heading(text):

        return SectionDetector.normalize_heading(
            text.replace("'", "’")
        )

    def lookup_heading(self, candidate):

        candidate = candidate.strip()

        if not candidate:
            return None

        if len(candidate) > 100:
            return None

        if len(candidate.split()) > 12:
            return None

        normalized = self.normalize_heading(
            candidate
        )

        return self.heading_index.get(normalized)

    def detect_heading(self, line):

        stripped = line.strip()

        section_type = self.lookup_heading(
            stripped
        )

        if section_type is not None:

            return (
                section_type,
                stripped,
                len(line)
            )

        if ":" in line:

            colon = line.index(":")

            candidate = line[:colon].strip()

            section_type = self.lookup_heading(
                candidate
            )

            if section_type is not None:

                return (
                    section_type,
                    candidate,
                    colon + 1
                )

        return None

    @staticmethod
    def create_section(
        text,
        section_type,
        heading,
        start,
        end
    ):

        while start < end and text[start].isspace():
            start += 1

        while end > start and text[end - 1].isspace():
            end -= 1

        return JobSection(
            section_type=section_type,
            heading=heading,
            content=text[start:end],
            start_char=start,
            end_char=end
        )

    def detect(self, text):

        if not isinstance(text, str):

            raise TypeError(
                "Job description must be a string."
            )

        if not text.strip():
            return []

        sections = []

        current_type = "unknown"
        current_heading = None
        current_start = 0

        offset = 0

        for line in text.splitlines(keepends=True):

            match = self.detect_heading(line)

            if match is not None:

                previous = self.create_section(
                    text,
                    current_type,
                    current_heading,
                    current_start,
                    offset
                )

                if previous.content:

                    sections.append(previous)

                (
                    current_type,
                    current_heading,
                    content_offset
                ) = match

                current_start = (
                    offset + content_offset
                )

            offset += len(line)

        final = self.create_section(
            text,
            current_type,
            current_heading,
            current_start,
            len(text)
        )

        if final.content:

            sections.append(final)

        return sections
