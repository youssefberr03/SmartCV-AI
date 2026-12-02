
import json
import re
import unicodedata

from langdetect import detect, DetectorFactory
from langdetect.lang_detect_exception import (
    LangDetectException
)

from .skill_extractor import SkillExtractor
from .job_section_detector import JobSectionDetector
from .job_text_normalizer import JobTextNormalizer
from .job_context_filter import JobContextFilter

from .job_models import (
    JobProfile,
    ExperienceRequirement
)


DetectorFactory.seed = 42


class JobExtractor:

    REQUIRED_PATTERN = re.compile(
        r"\b(?:required|mandatory|essential|"
        r"must have|must possess|minimum of|"
        r"at least|obligatoire|requis|requise|"
        r"indispensable|au moins|exige)\b"
    )

    PREFERRED_PATTERN = re.compile(
        r"\b(?:preferred|desirable|optional|"
        r"nice.to.have|a plus|advantage|"
        r"ideally|souhaite|souhaitee|"
        r"apprecie|appreciee|facultatif|"
        r"idealement|un plus)\b"
    )

    NOT_REQUIRED_PATTERN = re.compile(
        r"\b(?:not required|not mandatory|"
        r"not necessary|no experience|"
        r"non obligatoire|non requis|"
        r"pas obligatoire|pas necessaire|"
        r"aucune experience)\b"
    )

    EXPERIENCE_PATTERN = re.compile(
        r"(?<!\d)"
        r"(?P<minimum>\d{1,2}(?:[.,]\d+)?)"
        r"\s*"
        r"(?:"
        r"(?:-|to|a)\s*"
        r"(?P<maximum>\d{1,2}(?:[.,]\d+)?)"
        r"|\+"
        r")?"
        r"\s*(?:years?|ans?|annees?)\b"
        r"\s*(?:of|d[' ]|de)?\s*"
        r"(?:professional\s+|relevant\s+|"
        r"work\s+|proven\s+|hands.on\s+)?"
        r"(?:experience|experiences)\b"
    )

    EDUCATION_PATTERN = re.compile(
        r"\b(?:bachelor|master|doctorate|"
        r"phd|mba|degree|diplome|licence|"
        r"baccalaureat|bts|dut|bac\s*\+\s*[235]|"
        r"doctorat)\b"
    )

    LANGUAGE_PATTERN = re.compile(
        r"\b(?:english|french|spanish|german|"
        r"arabic|italian|portuguese|mandarin|"
        r"chinese|anglais|francais|espagnol|"
        r"allemand|arabe|italien|portugais|"
        r"chinois)\b"
    )

    REQUIREMENT_SECTIONS = {
        "required",
        "preferred",
        "qualifications",
        "education",
        "languages",
        "unknown",
        "overview"
    }

    EXCLUDED_SKILL_SECTIONS = {
        "company",
        "benefits",
        "application"
    }

    def __init__(self, skill_extractor=None):

        self.section_detector = JobSectionDetector()

        self.text_normalizer = JobTextNormalizer()

        self.context_filter = JobContextFilter()

        self.skill_extractor = (
            skill_extractor
            if skill_extractor is not None
            else SkillExtractor()
        )

    @staticmethod
    def normalize(text):

        text = unicodedata.normalize("NFKD", text)

        text = "".join(
            character
            for character in text
            if not unicodedata.combining(character)
        )

        return (
            text.casefold()
            .replace("–", "-")
            .replace("—", "-")
            .replace("’", "'")
        )

    @staticmethod
    def detect_language(text):

        try:

            language = detect(text)

            if language in {"en", "fr"}:

                return language

        except LangDetectException:

            pass

        return "unknown"

    @staticmethod
    def get_lines(text):

        return [
            line.strip(" \t•▪●")
            for line in text.splitlines()
            if line.strip(" \t•▪●")
        ]

    def classify_requirement(
        self,
        text,
        section_type
    ):

        normalized = self.normalize(text)

        if self.NOT_REQUIRED_PATTERN.search(
            normalized
        ):

            return "not_required"

        required = bool(
            self.REQUIRED_PATTERN.search(normalized)
        )

        preferred = bool(
            self.PREFERRED_PATTERN.search(normalized)
        )

        if required and preferred:

            return "conflicting"

        if preferred:

            return "preferred"

        if required:

            return "required"

        if section_type == "required":

            return "required"

        if section_type == "preferred":

            return "preferred"

        return "unspecified"

    @staticmethod
    def find_section(position, sections):

        for section in sections:

            if (
                section.start_char
                <= position
                < section.end_char
            ):

                return section

        return None

    @staticmethod
    def get_local_context(text, start, end):

        boundaries = "\n;!?"

        left = start
        right = end

        # Limit the left context to 350 characters.
        while (
            left > 0
            and start - left < 350
            and text[left - 1] not in boundaries
        ):

            if (
                left >= 2
                and text[left - 1].isspace()
                and text[left - 2] == "."
            ):
                break

            left -= 1

        # Limit the right context to 350 characters.
        while (
            right < len(text)
            and right - end < 350
            and text[right] not in boundaries
        ):

            if (
                text[right] == "."
                and (
                    right + 1 == len(text)
                    or text[right + 1].isspace()
                )
            ):
                break

            right += 1

        return text[left:right].strip()

    def extract_skills(
        self,
        text,
        language,
        sections
    ):

        result = self.skill_extractor.extract(
            text,
            language
        )

        skills = {}

        categories = [
            "skills",
            "negated_skills",
            "learning_skills",
            "interest_skills",
            "conflicting_skills"
        ]

        for category in categories:

            for skill in result.get(category, []):

                skill_id = skill["id"]

                if skill_id not in skills:

                    skills[skill_id] = {
                        "id": skill_id,
                        "label": skill["label"],
                        "source": skill["source"],
                        "mentions": []
                    }

                for mention in skill["mentions"]:

                    # Preserve existing rejected mentions.
                    if mention.get("status") == "rejected":

                        continue

                    section = self.find_section(
                        mention["start_char"],
                        sections
                    )

                    if section is None:

                        continue

                    section_type = section.section_type

                    # Ignore company descriptions,
                    # benefits and application instructions.
                    if section_type in (
                        self.EXCLUDED_SKILL_SECTIONS
                    ):

                        continue

                    context = self.get_local_context(
                        text,
                        mention["start_char"],
                        mention["end_char"]
                    )

                    # Apply the job-specific context filter.
                    decision = self.context_filter.classify(
                        label=skill["label"],
                        mention_text=mention["text"],
                        context=context
                    )

                    if not decision.accepted:

                        continue

                    requirement_type = (
                        self.classify_requirement(
                            context,
                            section_type
                        )
                    )

                    if (
                        mention["status"] == "negated"
                        and requirement_type
                        != "not_required"
                    ):

                        requirement_type = (
                            "not_required"
                        )

                    if mention["status"] in {
                        "learning",
                        "interest"
                    } and requirement_type == "required":

                        requirement_type = (
                            "unspecified"
                        )

                    skills[skill_id]["mentions"].append({
                        "text": mention["text"],

                        "start_char":
                            mention["start_char"],

                        "end_char":
                            mention["end_char"],

                        "section_type":
                            section_type,

                        "requirement_type":
                            requirement_type,

                        "context":
                            context
                    })

        classified = {
            "required": [],
            "preferred": [],
            "unspecified": [],
            "conflicting": []
        }

        for skill in skills.values():

            types = {
                mention["requirement_type"]
                for mention in skill["mentions"]
            }

            # Ignore skills with no accepted mentions.
            if not types:

                continue

            if (
                "conflicting" in types
                or (
                    "required" in types
                    and (
                        "preferred" in types
                        or "not_required" in types
                    )
                )
            ):

                final_type = "conflicting"

            elif "required" in types:

                final_type = "required"

            elif "preferred" in types:

                final_type = "preferred"

            elif "not_required" in types:

                # Do not create a positive requirement
                # from an explicitly unnecessary skill.
                continue

            elif "unspecified" in types:

                final_type = "unspecified"

            else:

                continue

            skill["requirement_type"] = final_type

            skill["mention_count"] = len(
                skill["mentions"]
            )

            classified[final_type].append(skill)

        return classified

    def extract_experience(self, sections):

        requirements = []
        seen = set()

        for section in sections:

            if (
                section.section_type
                not in self.REQUIREMENT_SECTIONS
            ):

                continue

            for line in self.get_lines(
                section.content
            ):

                normalized = self.normalize(line)

                requirement_type = (
                    self.classify_requirement(
                        line,
                        section.section_type
                    )
                )

                if requirement_type == "not_required":

                    continue

                for match in (
                    self.EXPERIENCE_PATTERN.finditer(
                        normalized
                    )
                ):

                    minimum = float(
                        match.group("minimum")
                        .replace(",", ".")
                    )

                    maximum = match.group("maximum")

                    if maximum is not None:

                        maximum = float(
                            maximum.replace(",", ".")
                        )

                    if minimum > 60:

                        continue

                    if maximum is not None:

                        if maximum < minimum:

                            continue

                    key = (
                        minimum,
                        maximum,
                        requirement_type,
                        line
                    )

                    if key in seen:

                        continue

                    seen.add(key)

                    requirements.append(
                        ExperienceRequirement(
                            minimum_years=minimum,
                            maximum_years=maximum,
                            requirement_type=(
                                requirement_type
                            ),
                            raw_text=line
                        )
                    )

        return requirements

    def extract_education(self, sections):

        requirements = []

        for section in sections:

            if (
                section.section_type
                not in self.REQUIREMENT_SECTIONS
            ):

                continue

            for line in self.get_lines(
                section.content
            ):

                if self.EDUCATION_PATTERN.search(
                    self.normalize(line)
                ):

                    requirements.append(line)

        return list(dict.fromkeys(requirements))

    def extract_languages(self, sections):

        requirements = []

        for section in sections:

            if (
                section.section_type
                not in self.REQUIREMENT_SECTIONS
            ):

                continue

            for line in self.get_lines(
                section.content
            ):

                if self.LANGUAGE_PATTERN.search(
                    self.normalize(line)
                ):

                    requirements.append(line)

        return list(dict.fromkeys(requirements))

    def extract_section_items(
        self,
        sections,
        section_types
    ):

        items = []

        for section in sections:

            if section.section_type in section_types:

                items.extend(
                    self.get_lines(section.content)
                )

        return list(dict.fromkeys(items))

    def extract(
        self,
        text,
        job_title="",
        company=None,
        language=None
    ):

        if not isinstance(text, str):

            raise TypeError(
                "Job description must be a string."
            )

        # Restore the job description structure.
        text = self.text_normalizer.normalize(text)

        language = (
            language
            if language is not None
            else self.detect_language(text)
        )

        profile = JobProfile(
            job_title=job_title,
            company=company,
            language=language
        )

        if not text.strip():

            profile.warnings.append(
                "Empty job description"
            )

            return profile

        if language not in {"en", "fr"}:

            profile.warnings.append(
                "Unsupported job description language"
            )

            return profile

        # Detect the job description sections.
        sections = self.section_detector.detect(
            text
        )

        profile.detected_sections = list(
            dict.fromkeys(
                section.section_type
                for section in sections
                if section.section_type != "unknown"
            )
        )

        # Extract and classify skills.
        skills = self.extract_skills(
            text,
            language,
            sections
        )

        profile.required_skills = (
            skills["required"]
        )

        profile.preferred_skills = (
            skills["preferred"]
        )

        profile.unspecified_skills = (
            skills["unspecified"]
        )

        profile.conflicting_skills = (
            skills["conflicting"]
        )

        # Extract professional experience requirements.
        profile.experience_requirements = (
            self.extract_experience(sections)
        )

        minimums = {
            requirement.minimum_years
            for requirement in (
                profile.experience_requirements
            )
            if requirement.requirement_type
            == "required"
        }

        if len(minimums) == 1:

            profile.minimum_experience_years = (
                next(iter(minimums))
            )

        elif len(minimums) > 1:

            profile.warnings.append(
                "Multiple experience requirements; "
                "no global minimum inferred"
            )

        # Extract education requirements.
        profile.education_requirements = (
            self.extract_education(sections)
        )

        # Extract language requirements.
        profile.language_requirements = (
            self.extract_languages(sections)
        )

        # Extract job responsibilities.
        profile.responsibilities = (
            self.extract_section_items(
                sections,
                {"responsibilities"}
            )
        )

        # Extract qualifications.
        profile.qualifications = (
            self.extract_section_items(
                sections,
                {
                    "required",
                    "preferred",
                    "qualifications"
                }
            )
        )

        # Extract employee benefits.
        profile.benefits = (
            self.extract_section_items(
                sections,
                {"benefits"}
            )
        )

        # Generate extraction warnings.
        if not profile.detected_sections:

            profile.warnings.append(
                "No explicit job sections detected"
            )

        if not profile.skill_count:

            profile.warnings.append(
                "No skills detected"
            )

        if profile.conflicting_skills:

            profile.warnings.append(
                "Conflicting skill requirements detected"
            )

        return profile


def main():

    sample = (
        "ABOUT THE ROLE\n"
        "We are looking for a Java developer.\n\n"

        "REQUIRED QUALIFICATIONS\n"
        "3+ years of professional experience.\n"
        "Java, Spring Boot and PostgreSQL.\n"
        "Bachelor's degree in Computer Science.\n\n"

        "PREFERRED QUALIFICATIONS\n"
        "Docker and Kubernetes.\n\n"

        "RESPONSIBILITIES\n"
        "Develop REST APIs."
        "Maintain backend applications.\n\n"

        "LANGUAGE REQUIREMENTS\n"
        "English B2 required.\n\n"

        "BENEFITS\n"
        "Flexible working hours.\n\n"

        "We are an equal opportunity employer "
        "and do not discriminate based on "
        "age, religion, pregnancy or disability.\n"
    )

    extractor = JobExtractor()

    profile = extractor.extract(
        sample,
        job_title="Java Backend Developer",
        company="ABC Company",
        language="en"
    )

    print(
        json.dumps(
            profile.to_dict(),
            ensure_ascii=False,
            indent=4
        )
    )


if __name__ == "__main__":
    main()
