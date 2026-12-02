
import argparse
import json
import time

from pathlib import Path
from datetime import date

import pandas as pd

from .candidate_extractor import CandidateExtractor


ROOT_DIR = Path(__file__).resolve().parents[2]

CLEANED_DIR = (
    ROOT_DIR / "data/processed/cleaned"
)

OUTPUT_DIR = (
    ROOT_DIR / "data/processed/profiles"
)

REPORT_DIR = ROOT_DIR / "reports/profiles"

SECTION_REPORT = (
    ROOT_DIR
    / "reports/sections/section_detection_report.csv"
)


def save_json(path, data):

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    path.write_text(
        json.dumps(
            data,
            ensure_ascii=False,
            indent=4
        ),
        encoding="utf-8"
    )


def run_batch(limit=None, reference_date=None):

    start_time = time.perf_counter()

    reference_date = reference_date or date.today()

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    documents = pd.read_csv(SECTION_REPORT)

    documents = documents[
        documents["status"] == "success"
    ]

    documents = documents.drop_duplicates(
        subset=["source_path"]
    )

    if limit is not None:
        documents = documents.head(limit)

    if documents.empty:
        raise RuntimeError(
            "No eligible resumes found."
        )

    extractor = CandidateExtractor(
        reference_date=reference_date
    )

    rows = []

    successful = 0
    failed = 0

    records = documents.to_dict(
        orient="records"
    )

    for index, document in enumerate(
        records,
        start=1
    ):

        source_path = (
            CLEANED_DIR / document["source_path"]
        )

        category = document["category"]

        language = document["language"]

        output_path = (
            OUTPUT_DIR
            / category
            / f"{source_path.stem}.json"
        )

        row = {
            "file_name": source_path.name,
            "category": category,
            "language": language,
            "status": "failed",
            "experience_count": 0,
            "education_count": 0,
            "skill_count": 0,
            "language_count": 0,
            "certification_count": 0,
            "project_count": 0,
            "total_experience_months": None,
            "warning_count": 0,
            "error": ""
        }

        try:

            text = source_path.read_text(
                encoding="utf-8"
            )

            profile = extractor.extract(
                text,
                language
            )

            profile_data = profile.to_dict()

            save_json(output_path, profile_data)

            row.update({
                "status": "success",
                "experience_count":
                    len(profile.experiences),
                "education_count":
                    len(profile.education),
                "skill_count":
                    len(profile.skills),
                "language_count":
                    len(profile.languages),
                "certification_count":
                    len(profile.certifications),
                "project_count":
                    len(profile.projects),
                "total_experience_months":
                    profile.total_experience_months,
                "warning_count":
                    len(profile.warnings)
            })

            successful += 1

        except Exception as error:

            failed += 1
            row["error"] = str(error)

        rows.append(row)

        if (
            index % 100 == 0
            or index == len(records)
        ):

            print(
                f"[{index}/{len(records)}] "
                f"Successful: {successful} | "
                f"Failed: {failed}"
            )

    report = pd.DataFrame(rows)

    report.to_csv(
        REPORT_DIR / "profile_extraction_report.csv",
        index=False,
        encoding="utf-8-sig"
    )

    valid = report[
        report["status"] == "success"
    ]

    durations = valid[
        "total_experience_months"
    ].dropna()

    def count_documents(column):

        return int(
            (valid[column] > 0).sum()
        )

    def average(column):

        if valid.empty:
            return 0.0

        return round(
            float(valid[column].mean()),
            2
        )

    summary = {
        "reference_date": reference_date.isoformat(),
        "total_documents": len(records),
        "successful": successful,
        "failed": failed,

        "documents_with_experience":
            count_documents("experience_count"),

        "documents_with_education":
            count_documents("education_count"),

        "documents_with_skills":
            count_documents("skill_count"),

        "documents_with_languages":
            count_documents("language_count"),

        "documents_with_certifications":
            count_documents("certification_count"),

        "documents_with_projects":
            count_documents("project_count"),

        "documents_with_calculable_experience":
            len(durations),

        "total_experiences":
            int(valid["experience_count"].sum()),

        "total_education_entries":
            int(valid["education_count"].sum()),

        "total_skills":
            int(valid["skill_count"].sum()),

        "average_experiences_per_resume":
            average("experience_count"),

        "average_skills_per_resume":
            average("skill_count"),

        "average_calculated_experience_years":
            round(
                float(durations.mean()) / 12,
                2
            ) if not durations.empty else None,

        "execution_time": round(
            time.perf_counter() - start_time,
            2
        )
    }

    save_json(
        REPORT_DIR / "profile_extraction_summary.json",
        summary
    )

    print("\nPROFILE EXTRACTION SUMMARY")

    print(
        json.dumps(
            summary,
            indent=4,
            ensure_ascii=False
        )
    )


def main():

    parser = argparse.ArgumentParser(
        description="Batch candidate profile extraction"
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None
    )

    parser.add_argument(
        "--reference-date",
        type=date.fromisoformat,
        default=None
    )

    args = parser.parse_args()

    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")

    run_batch(
        limit=args.limit,
        reference_date=args.reference_date
    )


if __name__ == "__main__":
    main()
