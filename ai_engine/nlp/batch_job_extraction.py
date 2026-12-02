
import argparse
import json
import re
import time

from pathlib import Path
from collections import Counter

import pandas as pd

from .job_extractor import JobExtractor
from ai_engine.preprocessing.text_cleaner import (
    TextCleaner
)


ROOT_DIR = Path(__file__).resolve().parents[2]

JOBS_FILE = (
    ROOT_DIR / "data/raw/jobs/postings.csv"
)

OUTPUT_DIR = (
    ROOT_DIR / "data/processed/jobs"
)

REPORT_DIR = ROOT_DIR / "reports/jobs"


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


def safe_filename(value):

    return re.sub(
        r"[^a-zA-Z0-9_-]",
        "_",
        str(value)
    )[:100]


def load_jobs(limit=None):

    dataframe = pd.read_csv(
        JOBS_FILE,
        dtype=str,
        keep_default_na=False,
        low_memory=False
    )

    if "description" not in dataframe.columns:

        raise ValueError(
            "Missing description column. "
            f"Available columns: {list(dataframe.columns)}"
        )

    dataframe = dataframe[
        dataframe["description"].str.strip() != ""
    ].copy()

    if "job_id" in dataframe.columns:

        has_id = (
            dataframe["job_id"].str.strip() != ""
        )

        identified = dataframe[has_id].drop_duplicates(
            subset=["job_id"]
        )

        unidentified = dataframe[~has_id]

        dataframe = pd.concat(
            [identified, unidentified]
        ).sort_index()

    dataframe["source_row"] = dataframe.index

    if limit is not None:

        dataframe = dataframe.sample(
            n=min(limit, len(dataframe)),
            random_state=42
        ).sort_index()

    return dataframe.to_dict(
        orient="records"
    )


def run_batch(limit=None):

    start_time = time.perf_counter()

    output_dir = OUTPUT_DIR
    report_dir = REPORT_DIR

    # Keep trial runs separate from the full dataset.
    if limit is not None:

        output_dir = (
            OUTPUT_DIR / f"sample_{limit}"
        )

        report_dir = (
            REPORT_DIR / f"sample_{limit}"
        )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    report_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    jobs = load_jobs(limit)

    if not jobs:

        raise RuntimeError(
            "No eligible job descriptions found."
        )

    cleaner = TextCleaner()
    extractor = JobExtractor()

    rows = []

    successful = 0
    failed = 0
    skipped = 0

    skill_frequency = Counter()
    required_frequency = Counter()
    preferred_frequency = Counter()

    print(
        f"Starting extraction of {len(jobs)} jobs..."
    )

    for index, job in enumerate(
        jobs,
        start=1
    ):

        source_row = job["source_row"]

        job_id = (
            job.get("job_id")
            or f"row_{source_row}"
        )

        title = job.get("title", "")

        company = (
            job.get("company_name") or None
        )

        filename = (
            f"{safe_filename(job_id)}"
            f"_{source_row}.json"
        )

        output_path = output_dir / filename

        row = {
            "job_id": job_id,
            "source_row": source_row,
            "job_title": title,
            "language": "unknown",
            "status": "failed",
            "skill_count": 0,
            "required_skill_count": 0,
            "preferred_skill_count": 0,
            "unspecified_skill_count": 0,
            "conflicting_skill_count": 0,
            "education_count": 0,
            "language_count": 0,
            "responsibility_count": 0,
            "experience_requirement_count": 0,
            "minimum_experience_years": None,
            "warning_count": 0,
            "output_path": "",
            "error": ""
        }

        try:

            raw_text = job["description"]

            cleaned_text = extractor.text_normalizer.normalize(
                raw_text
            )

            profile = extractor.extract(
                cleaned_text,
                job_title=title,
                company=company
            )

            row["language"] = profile.language

            if (
                not cleaned_text.strip()
                or profile.language not in {"en", "fr"}
            ):

                skipped += 1

                row["status"] = "skipped"

                row["error"] = "; ".join(
                    profile.warnings
                )

            else:

                profile_data = profile.to_dict()

                profile_data["job_id"] = job_id

                profile_data["source_row"] = (
                    source_row
                )

                profile_data["cleaned_description"] = (
                    cleaned_text
                )

                save_json(
                    output_path,
                    profile_data
                )

                row.update({
                    "status": "success",

                    "skill_count":
                        profile.skill_count,

                    "required_skill_count":
                        len(profile.required_skills),

                    "preferred_skill_count":
                        len(profile.preferred_skills),

                    "unspecified_skill_count":
                        len(profile.unspecified_skills),

                    "conflicting_skill_count":
                        len(profile.conflicting_skills),

                    "education_count":
                        len(
                            profile.education_requirements
                        ),

                    "language_count":
                        len(
                            profile.language_requirements
                        ),

                    "responsibility_count":
                        len(profile.responsibilities),

                    "experience_requirement_count":
                        len(
                            profile.experience_requirements
                        ),

                    "minimum_experience_years":
                        profile.minimum_experience_years,

                    "warning_count":
                        len(profile.warnings),

                    "output_path":
                        str(
                            output_path.relative_to(
                                OUTPUT_DIR
                            )
                        )
                })

                all_skills = (
                    profile.required_skills
                    + profile.preferred_skills
                    + profile.unspecified_skills
                    + profile.conflicting_skills
                )

                for skill in all_skills:

                    skill_frequency[
                        (skill["id"], skill["label"])
                    ] += 1

                for skill in profile.required_skills:

                    required_frequency[
                        skill["id"]
                    ] += 1

                for skill in profile.preferred_skills:

                    preferred_frequency[
                        skill["id"]
                    ] += 1

                successful += 1

        except Exception as error:

            failed += 1

            row["error"] = str(error)

        rows.append(row)

        if (
            index % 100 == 0
            or index == len(jobs)
        ):

            print(
                f"[{index}/{len(jobs)}] "
                f"Success: {successful} | "
                f"Skipped: {skipped} | "
                f"Failed: {failed}"
            )

    report = pd.DataFrame(rows)

    report.to_csv(
        report_dir / "job_extraction_report.csv",
        index=False,
        encoding="utf-8-sig"
    )

    valid = report[
        report["status"] == "success"
    ]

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

    def total(column):

        return int(
            valid[column].sum()
        )

    summary = {

        "total_documents": len(jobs),

        "successful": successful,

        "skipped": skipped,

        "failed": failed,

        "documents_with_skills":
            count_documents("skill_count"),

        "documents_with_required_skills":
            count_documents("required_skill_count"),

        "documents_with_preferred_skills":
            count_documents("preferred_skill_count"),

        "documents_with_unspecified_skills":
            count_documents("unspecified_skill_count"),

        "documents_with_conflicting_skills":
            count_documents("conflicting_skill_count"),

        "documents_with_experience_requirements":
            count_documents(
                "experience_requirement_count"
            ),

        "documents_with_education_requirements":
            count_documents("education_count"),

        "documents_with_language_requirements":
            count_documents("language_count"),

        "documents_with_responsibilities":
            count_documents("responsibility_count"),

        "total_skills":
            total("skill_count"),

        "unique_skill_ids":
            len({
                skill_id
                for skill_id, label
                in skill_frequency
            }),

        "total_required_skills":
            total("required_skill_count"),

        "total_preferred_skills":
            total("preferred_skill_count"),

        "total_unspecified_skills":
            total("unspecified_skill_count"),

        "total_conflicting_skills":
            total("conflicting_skill_count"),

        "average_skills_per_job":
            average("skill_count"),

        "average_required_skills_per_job":
            average("required_skill_count"),

        "average_preferred_skills_per_job":
            average("preferred_skill_count"),

        "languages": {
            str(language): int(count)
            for language, count in (
                report["language"].value_counts().items()
            )
        },

        "execution_time": round(
            time.perf_counter() - start_time,
            2
        )
    }

    save_json(
        report_dir / "job_extraction_summary.json",
        summary
    )

    frequency_rows = []

    for (
        skill_id,
        label
    ), frequency in skill_frequency.most_common():

        frequency_rows.append({

            "skill_id": skill_id,

            "skill": label,

            "document_frequency": frequency,

            "required_frequency":
                required_frequency[skill_id],

            "preferred_frequency":
                preferred_frequency[skill_id]
        })

    pd.DataFrame(
        frequency_rows,
        columns=[
            "skill_id",
            "skill",
            "document_frequency",
            "required_frequency",
            "preferred_frequency"
        ]
    ).to_csv(
        report_dir / "job_skill_frequency.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print("\nJOB EXTRACTION SUMMARY")

    print(
        json.dumps(
            summary,
            ensure_ascii=False,
            indent=4
        )
    )

    print("\nTOP 20 JOB SKILLS")

    for item in frequency_rows[:20]:

        print(
            f"{item['skill']}: "
            f"{item['document_frequency']}"
        )


def main():

    parser = argparse.ArgumentParser(
        description="Batch job profile extraction"
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None
    )

    args = parser.parse_args()

    if args.limit is not None and args.limit <= 0:

        parser.error(
            "--limit must be positive"
        )

    run_batch(
        limit=args.limit
    )


if __name__ == "__main__":
    main()
