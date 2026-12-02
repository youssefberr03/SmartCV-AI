
import re

from .job_section_detector import JobSectionDetector


class JobTextNormalizer:

    def __init__(self):

        headings = {
            heading
            for aliases in JobSectionDetector.HEADINGS.values()
            for heading in aliases
        }

        alternatives = "|".join(
            re.escape(heading)
            for heading in sorted(
                headings,
                key=len,
                reverse=True
            )
        )

        self.heading_pattern = re.compile(
            rf"(?P<heading>{alternatives})[ \t]*:",
            re.IGNORECASE
        )

    def normalize(self, text):

        if not isinstance(text, str):

            raise TypeError(
                "Job description must be a string."
            )

        text = text.replace("\r\n", "\n")
        text = text.replace("\r", "\n")

        # Restore glued sentence boundaries.
        text = re.sub(
            r"(?<=[a-z])\.(?=[A-Z][a-z]{2,}\b)",
            ".\n",
            text
        )

        # Restore bullet boundaries.
        text = re.sub(
            r"[ \t]*[•▪●■][ \t]*",
            "\n",
            text
        )

        # Restore glued hyphen-based bullet lists.
        text = re.sub(
            r"(?<=[a-z0-9.!?)])-(?=[ \t]+[A-Z])",
            "\n-",
            text
        )

        # Restore explicit job section boundaries.
        def replace_heading(match):

            heading = match.group("heading")

            start = match.start()
            end = match.end()

            previous = (
                text[start - 1]
                if start > 0
                else ""
            )

            following = (
                text[end:]
                .lstrip(" \t")
            )

            # Avoid matching headings inside ordinary words.
            if (
                previous
                and previous.isalpha()
                and not heading[0].isupper()
            ):
                return match.group(0)

            # Add a newline only when necessary.
            prefix = (
                "\n"
                if start > 0 and previous != "\n"
                else ""
            )

            suffix = (
                "\n"
                if following and not following.startswith("\n")
                else ""
            )

            return f"{prefix}{heading}:{suffix}"

        text = self.heading_pattern.sub(
            replace_heading,
            text
        )

        # Remove trailing horizontal whitespace.
        text = re.sub(
            r"[ \t]+\n",
            "\n",
            text
        )

        # Remove leading horizontal whitespace.
        text = re.sub(
            r"\n[ \t]+",
            "\n",
            text
        )

        # Preserve paragraph separation.
        text = re.sub(
            r"\n{3,}",
            "\n\n",
            text
        )

        return text.strip()


def main():

    sample = (
        "Minimum requirements:"
        "10+ years of experience."
        "Knowledge of Java and Python."
        "Preferred qualifications:"
        "Docker and Kubernetes."
        "Responsibilities:"
        "Develop applications.Maintain databases."
    )

    normalizer = JobTextNormalizer()

    normalized = normalizer.normalize(sample)

    normalized_again = normalizer.normalize(
        normalized
    )

    print("BEFORE:\n")
    print(sample)

    print("\nAFTER:\n")
    print(normalized)

    print("\nIDEMPOTENCE CHECK:")

    print(
        normalized == normalized_again
    )


if __name__ == "__main__":
    main()
