
import pytest

from ai_engine.nlp.section_detector import (
    SectionDetector
)

from ai_engine.nlp.section_models import (
    SectionType
)


@pytest.fixture(scope="module")
def detector():
    return SectionDetector()


@pytest.mark.parametrize(
    "original, expected",
    [
        ("SKILLS", "skills"),
        ("COMPÉTENCES", "competences"),
        ("Technical Skills:", "technical skills"),
        ("1. Education", "education"),
        ("• COMPÉTENCES", "competences"),
        ("Work    Experience", "work experience"),
        ("Centres d’intérêt", "centres d'interet"),
        ("EDUCATION & TRAINING",
         "education and training")
    ]
)
def test_heading_normalization(
    detector,
    original,
    expected
):
    assert detector.normalize_heading(
        original
    ) == expected


@pytest.mark.parametrize(
    "heading, language, expected",
    [
        ("TECHNICAL SKILLS", "en", SectionType.SKILLS),
        ("Work Experience", "en", SectionType.EXPERIENCE),
        ("Education", "en", SectionType.EDUCATION),
        ("Languages", "en", SectionType.LANGUAGES),
        ("Certifications", "en",
         SectionType.CERTIFICATIONS),
        ("Personal Projects", "en", SectionType.PROJECTS),
        ("Hobbies", "en", SectionType.INTERESTS),
        ("Professional Summary", "en",
         SectionType.SUMMARY),

        ("COMPÉTENCES", "fr", SectionType.SKILLS),
        ("Expériences professionnelles", "fr",
         SectionType.EXPERIENCE),
        ("Formation", "fr", SectionType.EDUCATION),
        ("Langues", "fr", SectionType.LANGUAGES),
        ("Certifications", "fr",
         SectionType.CERTIFICATIONS),
        ("Projets universitaires", "fr",
         SectionType.PROJECTS),
        ("Centres d'intérêt", "fr",
         SectionType.INTERESTS),
        ("Profil professionnel", "fr",
         SectionType.SUMMARY)
    ]
)
def test_heading_detection(
    detector,
    heading,
    language,
    expected
):

    match = detector.detect_heading(
        heading,
        language
    )

    assert match is not None
    assert match.section_type == expected


def test_english_resume(detector):

    text = (
        "TECHNICAL SKILLS\n"
        "Java, Python, Docker\n"
        "WORK EXPERIENCE\n"
        "Software Engineer\n"
        "EDUCATION\n"
        "Master in Computer Science"
    )

    result = detector.detect(text, "en")

    assert result.section_count == 3

    assert result.detected_section_types == [
        "skills",
        "experience",
        "education"
    ]

    assert result.sections[0].content == (
        "Java, Python, Docker"
    )


def test_french_resume(detector):

    text = (
        "COMPÉTENCES TECHNIQUES\n"
        "Java, SQL\n"
        "EXPÉRIENCES PROFESSIONNELLES\n"
        "Développeur Java\n"
        "FORMATION\n"
        "Master Informatique"
    )

    result = detector.detect(text, "fr")

    assert result.section_count == 3

    assert result.sections[1].content == (
        "Développeur Java"
    )


def test_inline_heading(detector):

    text = "Skills: Python, Docker"

    result = detector.detect(text, "en")

    assert result.section_count == 1
    assert result.sections[0].section_type == (
        SectionType.SKILLS
    )
    assert result.sections[0].content == (
        "Python, Docker"
    )


def test_inline_french_heading(detector):

    text = "Compétences : Java, PostgreSQL"

    result = detector.detect(text, "fr")

    assert result.sections[0].content == (
        "Java, PostgreSQL"
    )


def test_unknown_preamble(detector):

    text = (
        "John Doe\n"
        "Software Engineer\n"
        "SKILLS\n"
        "Java"
    )

    result = detector.detect(text, "en")

    assert result.section_count == 2

    assert result.sections[0].section_type == (
        SectionType.UNKNOWN
    )

    assert result.sections[0].content == (
        "John Doe\nSoftware Engineer"
    )


def test_no_headings(detector):

    text = "Java developer with five years of experience."

    result = detector.detect(text, "en")

    assert result.section_count == 1
    assert result.detected_section_count == 0

    assert result.sections[0].section_type == (
        SectionType.UNKNOWN
    )


def test_empty_document(detector):

    result = detector.detect("", "en")

    assert result.section_count == 0


def test_whitespace_document(detector):

    result = detector.detect(" \n  \n", "en")

    assert result.section_count == 0


def test_repeated_sections(detector):

    text = (
        "SKILLS\n"
        "Java\n"
        "EXPERIENCE\n"
        "Software Engineer\n"
        "SKILLS\n"
        "Python"
    )

    result = detector.detect(text, "en")

    skills_sections = result.get_sections(
        SectionType.SKILLS
    )

    assert len(skills_sections) == 2
    assert skills_sections[0].content == "Java"
    assert skills_sections[1].content == "Python"


def test_empty_section(detector):

    text = (
        "SKILLS\n"
        "EDUCATION\n"
        "Master"
    )

    result = detector.detect(text, "en")

    assert result.section_count == 2
    assert result.sections[0].content == ""


def test_mixed_language_headings(detector):

    text = (
        "TECHNICAL SKILLS\n"
        "Java\n"
        "FORMATION\n"
        "Master Informatique"
    )

    result = detector.detect(text, "en")

    assert result.detected_section_types == [
        "skills",
        "education"
    ]


def test_heading_inside_sentence(detector):

    text = (
        "I developed my technical skills "
        "during my internship."
    )

    result = detector.detect(text, "en")

    assert result.detected_section_count == 0


def test_character_offsets(detector):

    text = (
        "SKILLS\n"
        "Java, Python\n"
        "EDUCATION\n"
        "Master"
    )

    result = detector.detect(text, "en")

    for section in result.sections:

        start = section.content_start_char
        end = start + len(section.content)

        assert text[start:end] == section.content

        assert (
            section.start_char
            <= section.content_start_char
            <= section.end_char
        )


def test_windows_line_endings(detector):

    text = "SKILLS\r\nJava\r\nEDUCATION\r\nMaster"

    result = detector.detect(text, "en")

    assert result.section_count == 2
    assert result.sections[0].content == "Java"


def test_line_positions(detector):

    text = (
        "SKILLS\n"
        "Java\n"
        "Docker\n"
        "EDUCATION\n"
        "Master"
    )

    result = detector.detect(text, "en")

    assert result.sections[0].start_line == 1
    assert result.sections[0].end_line == 3

    assert result.sections[1].start_line == 4
    assert result.sections[1].end_line == 5


def test_json_serialization(detector):

    result = detector.detect(
        "SKILLS\nPython",
        "en"
    )

    data = result.to_dict()

    assert data["section_count"] == 1
    assert data["sections"][0]["section_type"] == (
        "skills"
    )


def test_unsupported_language(detector):

    with pytest.raises(ValueError):
        detector.detect("Example", "es")


def test_invalid_input(detector):

    with pytest.raises(TypeError):
        detector.detect(None, "en")

def test_additional_information(detector):

    text = (
        "INTERESTS\n"
        "Photography\n"
        "Additional Information\n"
        "Available immediately\n"
        "SKILLS\n"
        "Python"
    )

    result = detector.detect(text, "en")

    assert result.detected_section_types == [
        "interests",
        "additional_information",
        "skills"
    ]

    assert result.sections[0].content == (
        "Photography"
    )

    assert result.sections[1].content == (
        "Available immediately"
    )


def test_professional_affiliations(detector):

    text = (
        "Professional Affiliations\n"
        "Computer Science Association"
    )

    result = detector.detect(text, "en")

    assert result.sections[0].section_type == (
        SectionType.AFFILIATIONS
    )


def test_french_additional_information(detector):

    text = (
        "Informations complémentaires\n"
        "Disponible immédiatement"
    )

    result = detector.detect(text, "fr")

    assert result.sections[0].section_type == (
        SectionType.ADDITIONAL_INFORMATION
    )


def test_full_coverage(detector):

    text = (
        "SKILLS\n"
        "Java\n"
        "EDUCATION\n"
        "Master"
    )

    result = detector.detect(text, "en")

    assert result.section_coverage == 1.0

    assert result.unknown_character_count == 0


def test_partial_coverage(detector):

    text = "Unknown text\nSKILLS\nPython"

    result = detector.detect(text, "en")

    assert 0 < result.section_coverage < 1

    assert (
        result.classified_character_count
        + result.unknown_character_count
        == len(text)
    )


def test_no_coverage(detector):

    result = detector.detect(
        "A document without headings.",
        "en"
    )

    assert result.section_coverage == 0.0


def test_empty_document_coverage(detector):

    result = detector.detect("", "en")

    assert result.section_coverage == 0.0


def test_empty_section_count(detector):

    text = (
        "SKILLS\n"
        "EDUCATION\n"
        "Master"
    )

    result = detector.detect(text, "en")

    assert result.empty_section_count == 1


def test_audit_unknown_heading():

    from ai_engine.nlp.audit_section_detection import (
        SectionAuditor
    )

    auditor = SectionAuditor()

    assert auditor.is_candidate(
        "PROFESSIONAL TRAINING",
        "en"
    )


def test_audit_known_heading():

    from ai_engine.nlp.audit_section_detection import (
        SectionAuditor
    )

    auditor = SectionAuditor()

    assert not auditor.is_candidate(
        "TECHNICAL SKILLS",
        "en"
    )


def test_audit_regular_sentence():

    from ai_engine.nlp.audit_section_detection import (
        SectionAuditor
    )

    auditor = SectionAuditor()

    assert not auditor.is_candidate(
        "I developed my skills during my internship.",
        "en"
    )
