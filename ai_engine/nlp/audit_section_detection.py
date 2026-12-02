
import argparse
import json
import re

from collections import Counter
from pathlib import Path

import pandas as pd

from .section_detector import SectionDetector


ROOT_DIR = Path(__file__).resolve().parents[2]

CLEANED_DIR = ROOT_DIR / "data/processed/cleaned"

SECTION_REPORT = (
    ROOT_DIR
    / "reports/sections/section_detection_report.csv"
)

REPORT_DIR = ROOT_DIR / "reports/sections"


class SectionAuditor:

    MAX_HEADING_LENGTH = 80
    MAX_HEADING_WORDS = 8

    HEADING_HINTS = {
        "experience",
        "experiences",
        "education",
        "training",
        "skills",
        "qualifications",
        "summary",
        "profile",
        "background",
        "information",
        "professional",
        "career",
        "employment",
        "certifications",
        "certificates",
        "languages",
        "interests",
        "activities",
        "projects",
        "awards",
        "memberships",
        "affiliations",
        "competences",
        "formation",
        "formations",
        "diplomes",
        "langues",
        "profil",
        "parcours",
        "activites",
        "projets",
        "distinctions"
    }

    def __init__(self):

        self.detector = SectionDetector()

    def is_candidate(
        self,
        line,
        language
    ):

        candidate = line.strip()

        if not candidate:
            return False

        if len(candidate) > self.MAX_HEADING_LENGTH:
            return False

        if len(candidate.split()) > self.MAX_HEADING_WORDS:
            return False

        if self.detector.detect_heading(
            candidate,
            language
        ) is not None:
            return False

        if re.search(r"\d|@|https?://", candidate):
            return False

        if candidate.endswith(
            (".", "?", "!", ",")
        ):
            return False

        normalized = (
            self.detector.normalize_heading(
                candidate
            )
        )

        words = set(
            re.findall(
                r"[a-z]+",
                normalized
            )
        )

        if not words:
            return False

        has_heading_hint = bool(
            words & self.HEADING_HINTS
        )

        if not has_heading_hint:
            return False

        has_heading_style = (
            candidate.isupper()
            or candidate.istitle()
            or candidate.endswith(":")
        )

        return has_heading_style

    def find_candidates(
        self,
        text,
        language
    ):

        candidates = set()

        for line in text.splitlines():

            if self.is_candidate(
                line,
                language
            ):

                normalized = (
                    self.detector.normalize_heading(
                        line
                    )
                )

                candidates.add(
                    normalized
                )

        return candidates


def run_audit(min_frequency=3):

    dataframe = pd.read_csv(
        SECTION_REPORT
    )

    dataframe = dataframe[
        dataframe["status"] == "success"
    ]

    auditor = SectionAuditor()

    frequencies = Counter()

    analyzed = 0
    failed = 0
    documents_with_candidates = 0

    for document in dataframe.to_dict(
        orient="records"
    ):

        source_path = (
            CLEANED_DIR
            / document["source_path"]
        )

        try:

            text = source_path.read_text(
                encoding="utf-8"
            )

            candidates = auditor.find_candidates(
                text,
                document["language"]
            )

            frequencies.update(
                candidates
            )

            analyzed += 1

            if candidates:
                documents_with_candidates += 1

        except Exception as error:

            failed += 1

            print(
                f"[ERROR] "
                f"{source_path.name}: {error}"
            )

    rows = [
        {
            "candidate_heading": heading,
            "document_frequency": count
        }
        for heading, count
        in frequencies.most_common()
        if count >= min_frequency
    ]

    candidates_dataframe = pd.DataFrame(
        rows,
        columns=[
            "candidate_heading",
            "document_frequency"
        ]
    )

    candidates_dataframe.to_csv(
        REPORT_DIR / "unknown_headings.csv",
        index=False,
        encoding="utf-8-sig"
    )

    summary = {
        "analyzed_documents": analyzed,
        "failed_documents": failed,
        "documents_with_candidates":
            documents_with_candidates,
        "unique_candidates":
            len(frequencies),
        "frequent_candidates":
            len(candidates_dataframe),
        "minimum_document_frequency":
            min_frequency
    }

    with (
        REPORT_DIR / "section_audit_summary.json"
    ).open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\nSECTION AUDIT SUMMARY")

    print(
        json.dumps(
            summary,
            indent=4
        )
    )

    print("\nTOP UNKNOWN HEADING CANDIDATES")

    print(
        candidates_dataframe.head(30).to_string(
            index=False
        )
    )


def main():

    parser = argparse.ArgumentParser(
        description="Audit potential resume headings"
    )

    parser.add_argument(
        "--min-frequency",
        type=int,
        default=3
    )

    args = parser.parse_args()

    if args.min_frequency <= 0:
        parser.error(
            "--min-frequency must be positive"
        )

    run_audit(
        min_frequency=args.min_frequency
    )


if __name__ == "__main__":
    main()
