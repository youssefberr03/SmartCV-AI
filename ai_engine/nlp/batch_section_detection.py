
import argparse
import json
import time

from collections import Counter
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

from .section_detector import SectionDetector
from .section_models import SectionType


ROOT_DIR = Path(__file__).resolve().parents[2]

CLEANED_DIR = ROOT_DIR / "data/processed/cleaned"
OUTPUT_DIR = ROOT_DIR / "data/processed/sections"

LINGUISTIC_REPORT = (
    ROOT_DIR / "reports/linguistic/linguistic_report.csv"
)

REPORT_DIR = ROOT_DIR / "reports/sections"


def load_documents(limit=None):

    dataframe = pd.read_csv(
        LINGUISTIC_REPORT
    )

    dataframe = dataframe[
        (dataframe["status"] == "success")
        & dataframe["language"].isin(["en", "fr"])
    ]

    dataframe = dataframe.drop_duplicates(
        subset=["source_path"]
    )

    if limit is not None:
        dataframe = dataframe.head(limit)

    return dataframe.to_dict(
        orient="records"
    )


def save_json(path, data):

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with path.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            data,
            file,
            ensure_ascii=False,
            indent=4
        )


def save_coverage_plot(report_dataframe):

    successful = report_dataframe[
        report_dataframe["status"] == "success"
    ]

    if successful.empty:
        return

    coverage = (
        successful["section_coverage"] * 100
    )

    plt.figure(figsize=(10, 6))

    plt.hist(
        coverage,
        bins=20,
        range=(0, 100),
        edgecolor="black",
        alpha=0.8
    )

    plt.axvline(
        coverage.mean(),
        linestyle="--",
        label=(
            f"Mean: {coverage.mean():.2f}%"
        )
    )

    plt.title(
        "Resume Section Coverage Distribution"
    )

    plt.xlabel("Section coverage (%)")
    plt.ylabel("Number of resumes")

    plt.legend()
    plt.tight_layout()

    plt.savefig(
        REPORT_DIR / "section_coverage.png",
        dpi=200
    )

    plt.close()


def run_batch(limit=None):

    start_time = time.perf_counter()

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    detector = SectionDetector()

    documents = load_documents(limit)

    report_rows = []

    document_frequency = Counter()
    section_frequency = Counter()

    category_documents = Counter()
    category_sections = Counter()

    total_sections = 0
    total_detected_sections = 0
    total_empty_sections = 0

    total_characters = 0
    total_classified_characters = 0

    documents_without_sections = 0

    successful = 0
    failed = 0

    for index, document in enumerate(
        documents,
        start=1
    ):

        category = document["category"]
        language = document["language"]

        file_name = Path(
            document["file_name"]
        ).name

        source_path = (
            CLEANED_DIR
            / category
            / file_name
        )

        output_path = (
            OUTPUT_DIR
            / category
            / f"{source_path.stem}.json"
        )

        row = {
            "file_name": file_name,
            "category": category,
            "language": language,
            "source_path": str(
                source_path.relative_to(
                    CLEANED_DIR
                )
            ),
            "output_path": str(
                output_path.relative_to(
                    OUTPUT_DIR
                )
            ),
            "status": "failed",
            "section_count": 0,
            "detected_section_count": 0,
            "empty_section_count": 0,
            "character_count": 0,
            "classified_character_count": 0,
            "unknown_character_count": 0,
            "section_coverage": 0.0,
            "error": ""
        }

        try:

            text = source_path.read_text(
                encoding="utf-8"
            )

            result = detector.detect(
                text,
                language
            )

            result_data = result.to_dict()

            save_json(
                output_path,
                result_data
            )

            row.update({
                "status": "success",
                "section_count":
                    result.section_count,
                "detected_section_count":
                    result.detected_section_count,
                "empty_section_count":
                    result.empty_section_count,
                "character_count":
                    result.character_count,
                "classified_character_count":
                    result.classified_character_count,
                "unknown_character_count":
                    result.unknown_character_count,
                "section_coverage":
                    result.section_coverage
            })

            successful += 1

            category_documents[category] += 1

            total_sections += (
                result.section_count
            )

            total_detected_sections += (
                result.detected_section_count
            )

            total_empty_sections += (
                result.empty_section_count
            )

            total_characters += (
                result.character_count
            )

            total_classified_characters += (
                result.classified_character_count
            )

            if result.detected_section_count == 0:

                documents_without_sections += 1

            detected_types = set()

            for section in result.sections:

                if section.section_type == SectionType.UNKNOWN:
                    continue

                section_type = (
                    section.section_type.value
                )

                section_frequency[section_type] += 1

                detected_types.add(section_type)

            for section_type in detected_types:

                document_frequency[section_type] += 1

                category_sections[
                    (category, section_type)
                ] += 1

        except Exception as error:

            failed += 1

            row["error"] = str(error)

        report_rows.append(row)

        if (
            index % 100 == 0
            or index == len(documents)
        ):

            print(
                f"[{index}/{len(documents)}] "
                f"Successful: {successful} | "
                f"Failed: {failed}"
            )

    if not report_rows:
        raise RuntimeError(
            "No eligible documents found."
        )

    report_dataframe = pd.DataFrame(
        report_rows
    )

    report_dataframe.to_csv(
        REPORT_DIR / "section_detection_report.csv",
        index=False,
        encoding="utf-8-sig"
    )

    frequency_rows = []

    for section_type, count in (
        document_frequency.most_common()
    ):

        frequency_rows.append({
            "section_type": section_type,
            "document_frequency": count,
            "section_occurrences":
                section_frequency[section_type],
            "document_percentage": round(
                count / successful * 100,
                2
            ) if successful else 0
        })

    frequency_dataframe = pd.DataFrame(
        frequency_rows,
        columns=[
            "section_type",
            "document_frequency",
            "section_occurrences",
            "document_percentage"
        ]
    )

    frequency_dataframe.to_csv(
        REPORT_DIR / "section_frequency.csv",
        index=False,
        encoding="utf-8-sig"
    )

    category_rows = []

    for (
        category,
        section_type
    ), count in sorted(
        category_sections.items()
    ):

        category_rows.append({
            "category": category,
            "section_type": section_type,
            "document_frequency": count,
            "category_documents":
                category_documents[category],
            "category_percentage": round(
                count
                / category_documents[category]
                * 100,
                2
            )
        })

    pd.DataFrame(
        category_rows,
        columns=[
            "category",
            "section_type",
            "document_frequency",
            "category_documents",
            "category_percentage"
        ]
    ).to_csv(
        REPORT_DIR / "sections_by_category.csv",
        index=False,
        encoding="utf-8-sig"
    )

    successful_rows = report_dataframe[
        report_dataframe["status"] == "success"
    ]

    summary = {
        "total_documents": len(documents),
        "successful": successful,
        "failed": failed,
        "documents_with_sections":
            successful - documents_without_sections,
        "documents_without_sections":
            documents_without_sections,
        "total_sections": total_sections,
        "total_detected_sections":
            total_detected_sections,
        "total_empty_sections":
            total_empty_sections,
        "average_sections_per_document": round(
            total_detected_sections / successful,
            2
        ) if successful else 0,
        "total_characters":
            total_characters,
        "classified_characters":
            total_classified_characters,
        "unknown_characters":
            total_characters
            - total_classified_characters,
        "global_section_coverage": round(
            total_classified_characters
            / total_characters,
            6
        ) if total_characters else 0,
        "average_document_coverage": round(
            float(
                successful_rows[
                    "section_coverage"
                ].mean()
            ),
            6
        ) if successful else 0,
        "execution_time": round(
            time.perf_counter() - start_time,
            2
        )
    }

    save_json(
        REPORT_DIR / "section_detection_summary.json",
        summary
    )

    save_coverage_plot(
        report_dataframe
    )

    print("\nSECTION DETECTION SUMMARY")

    print(
        json.dumps(
            summary,
            indent=4,
            ensure_ascii=False
        )
    )

    print("\nSECTION FREQUENCY")

    print(
        frequency_dataframe.to_string(
            index=False
        )
    )


def main():

    parser = argparse.ArgumentParser(
        description="Batch resume section detection"
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None
    )

    args = parser.parse_args()

    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")

    run_batch(
        limit=args.limit
    )


if __name__ == "__main__":
    main()
