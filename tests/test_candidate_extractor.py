
import pytest

from datetime import date

from ai_engine.nlp.date_extractor import (
    DateExtractor
)

from ai_engine.nlp.candidate_extractor import (
    CandidateExtractor
)

from ai_engine.nlp.skill_extractor import (
    SkillExtractor
)


@pytest.fixture
def dates():

    return DateExtractor(
        reference_date=date(2026, 11, 26)
    )


@pytest.fixture(scope="module")
def extractor():

    repository = {}

    for skill in ["Java", "Python", "Docker"]:

        skill_id = f"test:{skill.lower()}"

        repository[skill_id] = {
            "id": skill_id,
            "source": "test",
            "skill_type": "skill",
            "labels": {
                "en": skill,
                "fr": skill
            },
            "aliases": {
                "en": [skill],
                "fr": [skill]
            }
        }

    return CandidateExtractor(
        skill_extractor=SkillExtractor(repository),
        reference_date=date(2026, 11, 26)
    )


@pytest.mark.parametrize(
    "original, expected",
    [
        ("January 2022", "2022-01"),
        ("Jan 2022", "2022-01"),
        ("Janvier 2022", "2022-01"),
        ("February 2023", "2023-02"),
        ("Février 2023", "2023-02"),
        ("12/2024", "2024-12"),
        ("2024-06", "2024-06"),
        ("2020", "2020")
    ]
)
def test_date_normalization(
    dates,
    original,
    expected
):

    result, precision = dates.parse_date(
        original
    )

    assert result == expected


def test_date_range(dates):

    periods = dates.extract(
        "January 2022 - December 2024"
    )

    assert len(periods) == 1

    assert periods[0].duration_months == 36


def test_french_date_range(dates):

    periods = dates.extract(
        "Janvier 2020 à Décembre 2021"
    )

    assert len(periods) == 1

    assert periods[0].duration_months == 24


def test_current_position(dates):

    periods = dates.extract(
        "January 2026 - Present"
    )

    assert periods[0].is_current

    assert periods[0].duration_months == 11


def test_overlapping_experience(dates):

    periods = dates.extract(
        "January 2020 - December 2022\n"
        "January 2022 - December 2024"
    )

    assert len(periods) == 2

    total = dates.calculate_total_experience(
        periods
    )

    assert total == 60


def test_non_overlapping_experience(dates):

    periods = dates.extract(
        "01/2020 - 12/2020\n"
        "01/2022 - 12/2022"
    )

    assert dates.calculate_total_experience(
        periods
    ) == 24


def test_year_precision(dates):

    periods = dates.extract(
        "2020 - 2024"
    )

    assert periods[0].start_precision == "year"

    assert periods[0].duration_months is None


def test_invalid_date_range(dates):

    assert dates.extract(
        "January 2025 - January 2022"
    ) == []


def test_experience_extraction(extractor):

    profile = extractor.extract(
        "WORK EXPERIENCE\n"
        "Software Engineer at ABC Company\n"
        "January 2022 - December 2024\n"
        "Developed software applications.",
        "en"
    )

    assert len(profile.experiences) == 1

    assert profile.experiences[0].job_title == (
        "Software Engineer"
    )

    assert profile.experiences[0].company == (
        "ABC Company"
    )

    assert profile.total_experience_months == 36


def test_education(extractor):

    profile = extractor.extract(
        "EDUCATION\n"
        "Master in Computer Science, 2022",
        "en"
    )

    assert profile.education[0].degree == "Master"

    assert profile.education[0].field == (
        "Computer Science"
    )

    assert profile.education[0].graduation_year == 2022


def test_language_levels(extractor):

    profile = extractor.extract(
        "LANGUAGES\n"
        "French: Native\n"
        "English: B2",
        "en"
    )

    levels = {
        item.language: item.level
        for item in profile.languages
    }

    assert levels["French"] == "Native"

    assert levels["English"] == "B2"


def test_french_languages(extractor):

    profile = extractor.extract(
        "LANGUES\n"
        "Français : courant\n"
        "Anglais : C1",
        "fr"
    )

    levels = {
        item.language: item.level
        for item in profile.languages
    }

    assert levels["French"] == "Fluent"

    assert levels["English"] == "C1"


def test_certifications(extractor):

    profile = extractor.extract(
        "CERTIFICATIONS\n"
        "AWS Certified Developer\n"
        "Oracle Certified Professional",
        "en"
    )

    assert len(profile.certifications) == 2


def test_skill_section_context(extractor):

    profile = extractor.extract(
        "TECHNICAL SKILLS\n"
        "Java\n"
        "Python",
        "en"
    )

    assert len(profile.skills) == 2

    assert all(
        skill["asserted_mentions"] > 0
        for skill in profile.skills
    )


def test_interest_section(extractor):

    profile = extractor.extract(
        "INTERESTS\n"
        "Python",
        "en"
    )

    assert len(profile.skills) == 0

    assert len(profile.interest_skills) == 1


def test_preserve_negation(extractor):

    profile = extractor.extract(
        "SKILLS\n"
        "No experience with Docker.",
        "en"
    )

    assert len(profile.skills) == 0

    assert len(profile.negated_skills) == 1


def test_preserve_learning(extractor):

    profile = extractor.extract(
        "SKILLS\n"
        "Currently learning Java.",
        "en"
    )

    assert len(profile.skills) == 0

    assert len(profile.learning_skills) == 1


def test_complete_profile(extractor):

    text = (
        "SUMMARY\n"
        "Software developer.\n"
        "SKILLS\n"
        "Java, Python\n"
        "EXPERIENCE\n"
        "Developer at ABC\n"
        "01/2022 - 12/2024\n"
        "EDUCATION\n"
        "Master in Computer Science\n"
        "LANGUAGES\n"
        "English: C1\n"
        "CERTIFICATIONS\n"
        "Oracle Certification"
    )

    profile = extractor.extract(text, "en")

    data = profile.to_dict()

    assert data["skill_count"] == 2
    assert data["experience_count"] == 1
    assert data["education_count"] == 1
    assert data["total_experience_years"] == 3.0
    assert len(data["languages"]) == 1
    assert len(data["certifications"]) == 1


def test_empty_profile(extractor):

    profile = extractor.extract("", "en")

    assert profile.skills == []
    assert profile.experiences == []
    assert profile.total_experience_months is None
