
import copy
import json
import re
import unicodedata

from .section_detector import SectionDetector
from .section_models import SectionType
from .skill_extractor import SkillExtractor
from .date_extractor import DateExtractor

from .profile_models import (
    CandidateProfile,
    ProfessionalExperience,
    Education,
    LanguageSkill
)


class CandidateExtractor:

    DEGREE_PATTERNS = {
        "PhD": r"\b(?:ph\.?d\.?|doctorate|doctorat)\b",
        "MBA": r"\bmba\b",
        "Master": r"\b(?:master|m\.?sc\.?)\b",
        "Bachelor": r"\b(?:bachelor|b\.?sc\.?)\b",
        "Licence": r"\blicence\b",
        "Associate": r"\bassociate[s]?\b",
        "Engineering Degree": (
            r"\b(?:engineering degree|"
            r"diplome d'ingenieur)\b"
        ),
        "BTS": r"\bbts\b",
        "DUT": r"\bdut\b",
        "High School": (
            r"\b(?:high school diploma|"
            r"baccalaureat)\b"
        )
    }

    INSTITUTION_PATTERN = re.compile(
        r"\b(?:university|college|school|"
        r"institute|universite|ecole|institut)\b",
        re.IGNORECASE
    )

    FIELD_PATTERN = re.compile(
        r"\b(?:master|bachelor|licence|"
        r"doctorat|phd|associate[s]?)"
        r"\s*(?:of|in|en|de|:)\s*"
        r"([^,\n;|]+)",
        re.IGNORECASE
    )

    LANGUAGES = {
        "English": ["english", "anglais"],
        "French": ["french", "francais"],
        "Arabic": ["arabic", "arabe"],
        "Spanish": ["spanish", "espagnol"],
        "German": ["german", "allemand"],
        "Italian": ["italian", "italien"],
        "Portuguese": ["portuguese", "portugais"],
        "Chinese": ["chinese", "mandarin", "chinois"],
        "Japanese": ["japanese", "japonais"],
        "Russian": ["russian", "russe"],
        "Dutch": ["dutch", "neerlandais"],
        "Turkish": ["turkish", "turc"],
        "Hindi": ["hindi"]
    }

    LEVEL_PATTERNS = {
        "Native": (
            r"\b(?:native|mother tongue|"
            r"langue maternelle|natif)\b"
        ),
        "Bilingual": r"\b(?:bilingual|bilingue)\b",
        "Fluent": r"\b(?:fluent|courant)\b",
        "Advanced": r"\b(?:advanced|avance)\b",
        "Intermediate": (
            r"\b(?:intermediate|intermediaire)\b"
        ),
        "Beginner": (
            r"\b(?:beginner|basic|debutant)\b"
        )
    }

    def __init__(
        self,
        skill_extractor=None,
        reference_date=None
    ):

        self.section_detector = SectionDetector()

        self.date_extractor = DateExtractor(
            reference_date=reference_date
        )

        self.skill_extractor = (
            skill_extractor
            if skill_extractor is not None
            else SkillExtractor()
        )

    @staticmethod
    def normalize(text):

        text = unicodedata.normalize("NFKD", text)

        return "".join(
            char for char in text
            if not unicodedata.combining(char)
        ).casefold()

    @staticmethod
    def get_lines(text):

        return [
            line.strip(" \t•▪●")
            for line in text.splitlines()
            if line.strip()
        ]

    def extract_experiences(self, sections):

        experiences = []

        for section in sections:

            lines = self.get_lines(section.content)

            for index, line in enumerate(lines):

                periods = self.date_extractor.extract(
                    line
                )

                if not periods:
                    continue

                for period in periods:

                    job_title = None
                    company = None

                    # Look for explicit title-company structure.
                    normalized_line = (
                        self.date_extractor.normalize_text(line)
                    )

                    normalized_line = (
                        normalized_line.replace(
                            period.raw_text,
                            ""
                        )
                    )

                    candidate = normalized_line.strip(
                        " ,;|-"
                    )

                    if not candidate and index > 0:
                        candidate = lines[index - 1]

                    title_match = re.search(
                        r"^(.+?)\s+(?:at|chez)\s+(.+)$",
                        candidate,
                        re.IGNORECASE
                    )

                    if title_match:

                        job_title = (
                            title_match.group(1).strip()
                        )

                        company = (
                            title_match.group(2).strip()
                        )

                    description_lines = []

                    for next_line in lines[index + 1:]:

                        if self.date_extractor.extract(
                            next_line
                        ):
                            break

                        description_lines.append(
                            next_line
                        )

                    description = "\n".join(
                        description_lines
                    )

                    experiences.append(
                        ProfessionalExperience(
                            job_title=job_title,
                            company=company,
                            date_range=period,
                            description=description,
                            raw_text=line
                        )
                    )

        return experiences

    def extract_education(self, sections):

        education = []

        for section in sections:

            for line in self.get_lines(section.content):

                normalized = self.normalize(line)

                degree = None
                field = None
                institution = None
                graduation_year = None

                for label, pattern in (
                    self.DEGREE_PATTERNS.items()
                ):

                    if re.search(pattern, normalized):
                        degree = label
                        break

                field_match = self.FIELD_PATTERN.search(
                    line
                )

                if field_match:
                    field = field_match.group(1).strip()

                if self.INSTITUTION_PATTERN.search(
                    normalized
                ):
                    institution = line

                years = re.findall(
                    r"\b(?:19\d{2}|20\d{2})\b",
                    line
                )

                if len(years) == 1:
                    graduation_year = int(years[0])

                if degree or institution:

                    education.append(
                        Education(
                            degree=degree,
                            field=field,
                            institution=institution,
                            graduation_year=graduation_year,
                            raw_text=line
                        )
                    )

        return education

    def extract_language_level(self, text):

        normalized = self.normalize(text)

        cefr_match = re.search(
            r"\b(a1|a2|b1|b2|c1|c2)\b",
            normalized
        )

        if cefr_match:
            return cefr_match.group(1).upper()

        for level, pattern in (
            self.LEVEL_PATTERNS.items()
        ):

            if re.search(pattern, normalized):
                return level

        return None

    def extract_languages(self, sections):

        detected = {}

        for section in sections:

            parts = re.split(
                r"[\n,;|]+",
                section.content
            )

            for part in parts:

                normalized = self.normalize(part)

                matches = []

                for language, aliases in (
                    self.LANGUAGES.items()
                ):

                    for alias in aliases:

                        match = re.search(
                            rf"\b{re.escape(alias)}\b",
                            normalized
                        )

                        if match:

                            matches.append(
                                (language, match.start())
                            )

                            break

                matches.sort(
                    key=lambda item: item[1]
                )

                for index, (language, start) in enumerate(
                    matches
                ):

                    end = (
                        matches[index + 1][1]
                        if index + 1 < len(matches)
                        else len(normalized)
                    )

                    level = self.extract_language_level(
                        normalized[start:end]
                    )

                    if (
                        language not in detected
                        or (
                            detected[language].level is None
                            and level is not None
                        )
                    ):

                        detected[language] = LanguageSkill(
                            language=language,
                            level=level
                        )

        return list(detected.values())

    @staticmethod
    def extract_section_items(sections):

        items = []

        for section in sections:

            for line in section.content.splitlines():

                line = line.strip(" \t•▪●")

                if line:

                    items.append(line)

        return list(dict.fromkeys(items))

    @staticmethod
    def find_section_type(
        position,
        sections
    ):

        for section in sections:

            if (
                section.content_start_char
                <= position
                < section.end_char
            ):
                return section.section_type

        return SectionType.UNKNOWN

    def extract_contextual_skills(
        self,
        text,
        language,
        sections
    ):

        original = self.skill_extractor.extract(
            text,
            language
        )

        result = copy.deepcopy(original)

        category_names = [
            "skills",
            "negated_skills",
            "learning_skills",
            "interest_skills",
            "conflicting_skills"
        ]

        all_skills = {}

        for category in category_names:

            for skill in result.get(category, []):

                all_skills[skill["id"]] = skill

            result[category] = []

        counter_mapping = {
            "asserted": "asserted_mentions",
            "mentioned": "mentioned_mentions",
            "negated": "negative_mentions",
            "learning": "learning_mentions",
            "interest": "interest_mentions"
        }

        for skill in all_skills.values():

            skill["positive_mentions"] = 0

            for counter in counter_mapping.values():
                skill[counter] = 0

            for mention in skill["mentions"]:

                section_type = self.find_section_type(
                    mention["start_char"],
                    sections
                )

                mention["section_type"] = (
                    section_type.value
                )

                status = mention["status"]

                # Preserve explicit negation and learning context.
                if status == "mentioned":

                    if section_type == SectionType.SKILLS:

                        status = "asserted"

                        mention["reason"] = (
                            "explicit_skills_section"
                        )

                    elif section_type == SectionType.INTERESTS:

                        status = "interest"

                        mention["reason"] = (
                            "interests_section"
                        )

                mention["status"] = status

                counter = counter_mapping.get(status)

                if counter:
                    skill[counter] += 1

                if status in {"asserted", "mentioned"}:
                    skill["positive_mentions"] += 1

            has_positive = (
                skill["positive_mentions"] > 0
            )

            has_negative = (
                skill["negative_mentions"] > 0
            )

            if has_positive and has_negative:

                result["conflicting_skills"].append(skill)

            elif has_positive:

                result["skills"].append(skill)

            elif has_negative:

                result["negated_skills"].append(skill)

            elif skill["learning_mentions"] > 0:

                result["learning_skills"].append(skill)

            elif skill["interest_mentions"] > 0:

                result["interest_skills"].append(skill)

        return result

    def extract(self, text, language="en"):

        section_result = self.section_detector.detect(
            text,
            language
        )

        profile = CandidateProfile(
            language=language,
            detected_sections=(
                section_result.detected_section_types
            )
        )

        profile.professional_summary = "\n".join(
            section.content
            for section in section_result.get_sections(
                SectionType.SUMMARY
            )
        )

        profile.experiences = self.extract_experiences(
            section_result.get_sections(
                SectionType.EXPERIENCE
            )
        )

        profile.education = self.extract_education(
            section_result.get_sections(
                SectionType.EDUCATION
            )
        )

        profile.languages = self.extract_languages(
            section_result.get_sections(
                SectionType.LANGUAGES
            )
        )

        profile.certifications = (
            self.extract_section_items(
                section_result.get_sections(
                    SectionType.CERTIFICATIONS
                )
            )
        )

        profile.projects = self.extract_section_items(
            section_result.get_sections(
                SectionType.PROJECTS
            )
        )

        skill_result = self.extract_contextual_skills(
            text,
            language,
            section_result.sections
        )

        profile.skills = skill_result["skills"]

        profile.negated_skills = (
            skill_result["negated_skills"]
        )

        profile.learning_skills = (
            skill_result["learning_skills"]
        )

        profile.interest_skills = (
            skill_result["interest_skills"]
        )

        profile.conflicting_skills = (
            skill_result["conflicting_skills"]
        )

        periods = [
            experience.date_range
            for experience in profile.experiences
            if experience.date_range is not None
        ]

        profile.total_experience_months = (
            self.date_extractor.calculate_total_experience(
                periods
            )
        )

        if not section_result.detected_section_count:

            profile.warnings.append(
                "No explicit resume sections detected"
            )

        if not profile.experiences:

            profile.warnings.append(
                "No dated professional experience detected"
            )

        if any(
            period.duration_months is None
            for period in periods
        ):

            profile.warnings.append(
                "Experience duration is incomplete "
                "because some dates lack month precision"
            )

        return profile


def main():

    sample = (
        "PROFESSIONAL SUMMARY\n"
        "Java software engineer.\n\n"

        "TECHNICAL SKILLS\n"
        "Java, Python, Docker, PostgreSQL\n\n"

        "WORK EXPERIENCE\n"
        "Software Engineer at ABC Company\n"
        "January 2022 - December 2024\n"
        "Developed REST APIs.\n\n"

        "EDUCATION\n"
        "Master in Computer Science, 2021\n\n"

        "LANGUAGES\n"
        "French: Native\n"
        "English: B2\n\n"

        "CERTIFICATIONS\n"
        "AWS Certified Developer\n\n"

        "INTERESTS\n"
        "Machine Learning\n"
    )

    extractor = CandidateExtractor()

    profile = extractor.extract(sample, "en")

    print(
        json.dumps(
            profile.to_dict(),
            ensure_ascii=False,
            indent=4
        )
    )


if __name__ == "__main__":
    main()
