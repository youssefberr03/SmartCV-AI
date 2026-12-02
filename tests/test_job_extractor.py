
import re
import pytest

from ai_engine.nlp.job_extractor import JobExtractor

from ai_engine.nlp.job_section_detector import (
    JobSectionDetector
)
from ai_engine.nlp.job_context_filter import (
    JobContextFilter
)

from ai_engine.nlp.job_text_normalizer import (
    JobTextNormalizer
)

class MockSkillExtractor:

    SKILLS = [
        "Java",
        "Python",
        "Docker",
        "Kubernetes",
        "PostgreSQL",
        "Spring Boot"
    ]

    def extract(self, text, language="en"):

        skills = []

        for skill in self.SKILLS:

            matches = list(
                re.finditer(
                    rf"\b{re.escape(skill)}\b",
                    text,
                    re.IGNORECASE
                )
            )

            if not matches:

                continue

            skills.append({
                "id": f"test:{skill.lower()}",
                "label": skill,
                "source": "test",
                "mentions": [
                    {
                        "text": match.group(0),
                        "start_char": match.start(),
                        "end_char": match.end(),
                        "status": "mentioned"
                    }
                    for match in matches
                ]
            })

        return {
            "skills": skills,
            "negated_skills": [],
            "preferred_skills": [],
            "learning_skills": [],
            "interest_skills": [],
            "conflicting_skills": []
        }


@pytest.fixture
def detector():

    return JobSectionDetector()


@pytest.fixture
def extractor():

    return JobExtractor(
        skill_extractor=MockSkillExtractor()
    )


def get_labels(skills):

    return {
        skill["label"]
        for skill in skills
    }


def test_english_sections(detector):

    sections = detector.detect(
        "REQUIRED QUALIFICATIONS\n"
        "Java and Python\n"
        "PREFERRED QUALIFICATIONS\n"
        "Docker"
    )

    assert len(sections) == 2

    assert sections[0].section_type == "required"

    assert sections[1].section_type == "preferred"


def test_french_sections(detector):

    sections = detector.detect(
        "COMPÉTENCES REQUISES\n"
        "Java\n"
        "COMPÉTENCES SOUHAITÉES\n"
        "Docker"
    )

    assert sections[0].section_type == "required"

    assert sections[1].section_type == "preferred"


def test_inline_sections(detector):

    sections = detector.detect(
        "Required skills: Java, Python\n"
        "Preferred skills: Docker"
    )

    assert sections[0].content == "Java, Python"

    assert sections[1].content == "Docker"


def test_section_offsets(detector):

    text = (
        "Required skills: Java\n"
        "Preferred skills: Docker"
    )

    sections = detector.detect(text)

    for section in sections:

        assert text[
            section.start_char:section.end_char
        ] == section.content


def test_unknown_section(detector):

    sections = detector.detect(
        "We are looking for a software engineer."
    )

    assert len(sections) == 1

    assert sections[0].section_type == "unknown"


def test_empty_sections(detector):

    assert detector.detect("") == []


def test_required_skills(extractor):

    profile = extractor.extract(
        "REQUIRED SKILLS\n"
        "Java and PostgreSQL.",
        language="en"
    )

    assert get_labels(
        profile.required_skills
    ) == {"Java", "PostgreSQL"}


def test_preferred_skills(extractor):

    profile = extractor.extract(
        "PREFERRED SKILLS\n"
        "Docker and Kubernetes.",
        language="en"
    )

    assert get_labels(
        profile.preferred_skills
    ) == {"Docker", "Kubernetes"}


def test_unspecified_skills(extractor):

    profile = extractor.extract(
        "Our applications use Python.",
        language="en"
    )

    assert get_labels(
        profile.unspecified_skills
    ) == {"Python"}

    assert profile.required_skills == []


def test_explicit_required_context(extractor):

    profile = extractor.extract(
        "Java is required.",
        language="en"
    )

    assert get_labels(
        profile.required_skills
    ) == {"Java"}


def test_explicit_preferred_context(extractor):

    profile = extractor.extract(
        "Docker is preferred.",
        language="en"
    )

    assert get_labels(
        profile.preferred_skills
    ) == {"Docker"}


def test_not_required(extractor):

    profile = extractor.extract(
        "Kubernetes experience is not required.",
        language="en"
    )

    assert profile.required_skills == []

    assert profile.skill_count == 0


def test_preferred_overrides_section(extractor):

    profile = extractor.extract(
        "REQUIRED QUALIFICATIONS\n"
        "Docker is preferred.",
        language="en"
    )

    assert get_labels(
        profile.preferred_skills
    ) == {"Docker"}

    assert profile.required_skills == []


def test_conflicting_requirements(extractor):

    profile = extractor.extract(
        "REQUIRED SKILLS\n"
        "Java\n"
        "PREFERRED SKILLS\n"
        "Java",
        language="en"
    )

    assert get_labels(
        profile.conflicting_skills
    ) == {"Java"}

    assert profile.required_skills == []


def test_company_section_exclusion(extractor):

    profile = extractor.extract(
        "ABOUT US\n"
        "Our company develops Java applications.",
        language="en"
    )

    assert profile.skill_count == 0


def test_minimum_experience(extractor):

    profile = extractor.extract(
        "REQUIRED QUALIFICATIONS\n"
        "3+ years of professional experience.",
        language="en"
    )

    assert profile.minimum_experience_years == 3


def test_experience_range(extractor):

    profile = extractor.extract(
        "REQUIRED QUALIFICATIONS\n"
        "2-5 years of experience.",
        language="en"
    )

    requirement = profile.experience_requirements[0]

    assert requirement.minimum_years == 2

    assert requirement.maximum_years == 5


def test_french_experience(extractor):

    profile = extractor.extract(
        "COMPÉTENCES REQUISES\n"
        "3 ans d'expérience.",
        language="fr"
    )

    assert profile.minimum_experience_years == 3


def test_preferred_experience(extractor):

    profile = extractor.extract(
        "PREFERRED QUALIFICATIONS\n"
        "5 years of experience.",
        language="en"
    )

    assert profile.minimum_experience_years is None

    assert (
        profile.experience_requirements[0]
        .requirement_type
    ) == "preferred"


def test_multiple_experience_requirements(extractor):

    profile = extractor.extract(
        "REQUIRED QUALIFICATIONS\n"
        "5 years of experience with Java.\n"
        "2 years of experience with Docker.",
        language="en"
    )

    assert len(
        profile.experience_requirements
    ) == 2

    assert profile.minimum_experience_years is None


def test_education_requirement(extractor):

    profile = extractor.extract(
        "REQUIRED QUALIFICATIONS\n"
        "Bachelor's degree in Computer Science.",
        language="en"
    )

    assert len(
        profile.education_requirements
    ) == 1


def test_language_requirement(extractor):

    profile = extractor.extract(
        "LANGUAGE REQUIREMENTS\n"
        "English B2 required.",
        language="en"
    )

    assert profile.language_requirements == [
        "English B2 required."
    ]


def test_responsibilities(extractor):

    profile = extractor.extract(
        "RESPONSIBILITIES\n"
        "Develop REST APIs.\n"
        "Maintain backend applications.",
        language="en"
    )

    assert len(profile.responsibilities) == 2


def test_benefits(extractor):

    profile = extractor.extract(
        "BENEFITS\n"
        "Flexible working hours.",
        language="en"
    )

    assert len(profile.benefits) == 1


def test_unsupported_language(extractor):

    profile = extractor.extract(
        "Buscamos un desarrollador.",
        language="es"
    )

    assert profile.language == "es"

    assert profile.skill_count == 0

    assert profile.warnings


def test_complete_job_profile(extractor):

    text = (
        "REQUIRED QUALIFICATIONS\n"
        "Java and Spring Boot.\n"
        "3+ years of experience.\n"
        "Bachelor's degree in Computer Science.\n"

        "PREFERRED QUALIFICATIONS\n"
        "Docker.\n"

        "RESPONSIBILITIES\n"
        "Develop software applications.\n"
    )

    profile = extractor.extract(
        text,
        job_title="Software Engineer",
        company="ABC Company",
        language="en"
    )

    data = profile.to_dict()

    assert data["job_title"] == "Software Engineer"

    assert data["required_skill_count"] == 2

    assert data["preferred_skill_count"] == 1

    assert data["skill_count"] == 3

    assert data["minimum_experience_years"] == 3

    assert len(data["education_requirements"]) == 1

    assert len(data["responsibilities"]) == 1


def test_empty_job_profile(extractor):

    profile = extractor.extract(
        "",
        language="en"
    )

    assert profile.skill_count == 0

    assert profile.minimum_experience_years is None


@pytest.mark.parametrize(
    "label, mention, context, expected",
    [
        (
            "pregnancy",
            "pregnancy",
            "We recruit without regard to pregnancy.",
            False
        ),
        (
            "pregnancy",
            "pregnancy",
            "Knowledge of pregnancy-related procedures.",
            True
        ),
        (
            "LESS",
            "Less",
            "Less than one year of experience.",
            False
        ),
        (
            "LESS",
            "LESS",
            "Experience with CSS, Sass and LESS.",
            True
        ),
        (
            "LESS",
            "less",
            "More or less than the posted range.",
            False
        ),
        (
            "history",
            "history",
            "Criminal history check required.",
            False
        ),
        (
            "history",
            "history",
            "Master's degree in history.",
            True
        ),
        (
            "history",
            "history",
            "Collect the patient's medical history.",
            False
        ),
        (
            "energy",
            "energy",
            "High energy and positive attitude.",
            False
        ),
        (
            "energy",
            "energy",
            "Knowledge of renewable energy systems.",
            True
        ),
        (
            "application process",
            "application process",
            "Reasonable accommodation during "
            "the application process.",
            False
        ),
        (
            "company policies",
            "company policy",
            "Annual bonus according to company policy.",
            False
        ),
        (
            "company policies",
            "company policies",
            "Ensure compliance with company policies.",
            True
        )
    ]
)
def test_job_context_filter(
    label,
    mention,
    context,
    expected
):

    context_filter = JobContextFilter()

    result = context_filter.classify(
        label,
        mention,
        context
    )

    assert result.accepted == expected


def test_glued_job_headings():

    normalizer = JobTextNormalizer()

    text = (
        "Required skills:Java"
        "Preferred skills:Docker"
    )

    normalized = normalizer.normalize(text)

    sections = JobSectionDetector().detect(
        normalized
    )

    assert len(sections) == 2

    assert sections[0].section_type == "required"

    assert sections[0].content == "Java"

    assert sections[1].section_type == "preferred"

    assert sections[1].content == "Docker"


def test_glued_sentences():

    normalizer = JobTextNormalizer()

    result = normalizer.normalize(
        "Develop applications.Maintain databases."
    )

    assert result == (
        "Develop applications.\n"
        "Maintain databases."
    )


def test_preserve_technical_names():

    normalizer = JobTextNormalizer()

    text = "Experience with Node.js, C++, C# and .NET."

    assert normalizer.normalize(text) == text


def test_normalization_idempotence():

    normalizer = JobTextNormalizer()

    text = (
        "Required skills:Java"
        "Preferred skills:Docker"
    )

    once = normalizer.normalize(text)

    twice = normalizer.normalize(once)

    assert once == twice


def test_glued_requirements_integration(extractor):

    profile = extractor.extract(
        "Required skills:Java"
        "Preferred skills:Docker",
        language="en"
    )

    assert get_labels(
        profile.required_skills
    ) == {"Java"}

    assert get_labels(
        profile.preferred_skills
    ) == {"Docker"}


def test_discrimination_integration(extractor):

    profile = extractor.extract(
        "Required skills:\n"
        "Java.\n"
        "We are an equal opportunity employer "
        "and do not discriminate against Python users.",
        language="en"
    )

    assert get_labels(
        profile.required_skills
    ) == {"Java"}


def test_local_context_size(extractor):

    text = (
        "a" * 1000
        + " Java "
        + "b" * 1000
    )

    start = text.index("Java")

    context = extractor.get_local_context(
        text,
        start,
        start + 4
    )

    assert len(context) <= 704

