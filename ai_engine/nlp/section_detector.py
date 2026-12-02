
import json
import re
import unicodedata

from dataclasses import dataclass

from .section_models import (
    SectionType,
    ResumeSection,
    SectionDetectionResult
)

from .section_headings import SECTION_HEADINGS


@dataclass(frozen=True)
class HeadingMatch:
    section_type: SectionType
    heading: str
    start_offset: int
    content_offset: int


class SectionDetector:

    SUPPORTED_LANGUAGES = {"en", "fr"}

    MAX_HEADING_LENGTH = 100
    MAX_HEADING_WORDS = 12

    def __init__(self):
        self.heading_indexes = {
            language: self.build_heading_index(language)
            for language in self.SUPPORTED_LANGUAGES
        }

    @staticmethod
    def normalize_heading(heading):

        normalized = unicodedata.normalize(
            "NFKD",
            heading
        )

        normalized = "".join(
            character
            for character in normalized
            if not unicodedata.combining(character)
        )

        normalized = normalized.casefold()

        normalized = normalized.replace("’", "'")
        normalized = normalized.replace("`", "'")
        normalized = normalized.replace("–", "-")
        normalized = normalized.replace("—", "-")

        normalized = re.sub(
            r"\s*&\s*",
            " and ",
            normalized
        )

        normalized = re.sub(
            r"^\s*\d+[.)-]\s*",
            "",
            normalized
        )

        normalized = normalized.strip(
            " \t:;.-_•●▪■"
        )

        normalized = re.sub(
            r"\s+",
            " ",
            normalized
        )

        return normalized.strip()

    def build_heading_index(self, language):

        index = {}

        for section_type, translations in (
            SECTION_HEADINGS.items()
        ):

            aliases = set(
                translations.get(language, [])
            )

            # Support mixed-language resumes.
            other_language = (
                "fr" if language == "en" else "en"
            )

            aliases.update(
                translations.get(other_language, [])
            )

            for alias in aliases:

                normalized = self.normalize_heading(
                    alias
                )

                existing = index.get(normalized)

                if (
                    existing is not None
                    and existing != section_type
                ):
                    raise ValueError(
                        f"Ambiguous section heading: {alias}"
                    )

                index[normalized] = section_type

        return index

    def is_valid_heading_candidate(self, candidate):

        if not candidate:
            return False

        if len(candidate) > self.MAX_HEADING_LENGTH:
            return False

        if len(candidate.split()) > self.MAX_HEADING_WORDS:
            return False

        return True

    def lookup_heading(self, candidate, language):

        if not self.is_valid_heading_candidate(
            candidate
        ):
            return None

        normalized = self.normalize_heading(
            candidate
        )

        return self.heading_indexes[language].get(
            normalized
        )

    def detect_heading(self, line, language):

        stripped = line.strip()

        if not stripped:
            return None

        leading_spaces = len(line) - len(
            line.lstrip()
        )

        # Handle standalone headings.
        section_type = self.lookup_heading(
            stripped,
            language
        )

        if section_type is not None:

            return HeadingMatch(
                section_type=section_type,
                heading=stripped,
                start_offset=leading_spaces,
                content_offset=len(line)
            )

        # Handle headings with inline content.
        if ":" in line:

            colon_position = line.index(":")

            candidate = line[
                :colon_position
            ].strip()

            section_type = self.lookup_heading(
                candidate,
                language
            )

            if section_type is not None:

                content_offset = colon_position + 1

                while (
                    content_offset < len(line)
                    and line[content_offset] in " \t"
                ):
                    content_offset += 1

                return HeadingMatch(
                    section_type=section_type,
                    heading=candidate,
                    start_offset=leading_spaces,
                    content_offset=content_offset
                )

        return None

    @staticmethod
    def trim_content(text, start_char, end_char):

        while (
            start_char < end_char
            and text[start_char].isspace()
        ):
            start_char += 1

        while (
            end_char > start_char
            and text[end_char - 1].isspace()
        ):
            end_char -= 1

        return (
            text[start_char:end_char],
            start_char
        )

    def create_section(
        self,
        text,
        section_type,
        heading,
        section_start,
        section_end,
        content_start,
        start_line,
        end_line
    ):

        content, normalized_start = self.trim_content(
            text,
            content_start,
            section_end
        )

        return ResumeSection(
            section_type=section_type,
            heading=heading,
            content=content,
            start_char=section_start,
            end_char=section_end,
            content_start_char=normalized_start,
            start_line=start_line,
            end_line=end_line
        )

    def detect(self, text, language="en"):

        if not isinstance(text, str):
            raise TypeError(
                "Input text must be a string."
            )

        if language not in self.SUPPORTED_LANGUAGES:
            raise ValueError(
                f"Unsupported language: {language}"
            )

        lines = text.splitlines(keepends=True)

        result = SectionDetectionResult(
            language=language,
            character_count=len(text),
            line_count=len(lines)
        )

        if not text.strip():
            return result

        current_type = SectionType.UNKNOWN
        current_heading = None

        current_start = 0
        current_content_start = 0
        current_start_line = 1

        character_offset = 0

        for line_number, line in enumerate(
            lines,
            start=1
        ):

            heading_match = self.detect_heading(
                line,
                language
            )

            if heading_match is None:
                character_offset += len(line)
                continue

            # Close the previous section.
            if character_offset > current_start:

                previous_section = self.create_section(
                    text=text,
                    section_type=current_type,
                    heading=current_heading,
                    section_start=current_start,
                    section_end=character_offset,
                    content_start=current_content_start,
                    start_line=current_start_line,
                    end_line=line_number - 1
                )

                if (
                    previous_section.content
                    or previous_section.heading is not None
                ):
                    result.sections.append(
                        previous_section
                    )

            # Initialize the newly detected section.
            current_type = heading_match.section_type
            current_heading = heading_match.heading

            current_start = (
                character_offset
                + heading_match.start_offset
            )

            current_content_start = (
                character_offset
                + heading_match.content_offset
            )

            current_start_line = line_number

            character_offset += len(line)

        # Close the final section.
        final_section = self.create_section(
            text=text,
            section_type=current_type,
            heading=current_heading,
            section_start=current_start,
            section_end=len(text),
            content_start=current_content_start,
            start_line=current_start_line,
            end_line=len(lines)
        )

        if (
            final_section.content
            or final_section.heading is not None
        ):
            result.sections.append(final_section)

        return result


def main():

    sample_text = (
        "John Doe\n"
        "Software Engineer\n\n"
        "PROFESSIONAL SUMMARY\n"
        "Java developer with 3 years of experience.\n\n"
        "TECHNICAL SKILLS\n"
        "Java, Python, SQL, Docker\n\n"
        "WORK EXPERIENCE\n"
        "Software Engineer at ABC Company\n"
        "2022 - 2025\n\n"
        "EDUCATION\n"
        "Master in Computer Science\n\n"
        "LANGUAGES: English, French\n"
    )

    detector = SectionDetector()

    result = detector.detect(
        sample_text,
        language="en"
    )

    print(
        json.dumps(
            result.to_dict(),
            ensure_ascii=False,
            indent=4
        )
    )


if __name__ == "__main__":
    main()
