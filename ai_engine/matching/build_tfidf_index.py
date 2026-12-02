
import argparse
import json
import time

from pathlib import Path

from .tfidf_matcher import TfidfMatcher
from .tfidf_models import TfidfConfig
from .job_ranker import JobRanker


ROOT_DIR = Path(__file__).resolve().parents[2]

INDEX_DIR = (
    ROOT_DIR / "data/processed/indexes/tfidf"
)

REPORT_DIR = (
    ROOT_DIR / "reports/matching/tfidf"
)


def build_document(job):

    title = job.get("job_title") or ""

    description = (
        job.get("cleaned_description") or ""
    )

    return "\n".join(
        part.strip()
        for part in [title, description]
        if part.strip()
    )


def build_index(
    limit=None,
    max_features=100_000,
    min_df=2
):

    start_time = time.perf_counter()

    documents = []
    metadata = []

    analyzed = 0
    failed = 0
    skipped = 0

    if limit is None:

        index_dir = INDEX_DIR
        report_dir = REPORT_DIR

    else:

        index_dir = (
            INDEX_DIR / f"sample_{limit}"
        )

        report_dir = (
            REPORT_DIR / f"sample_{limit}"
        )

    print("Loading job descriptions...")

    for path in JobRanker.iter_jobs(
        limit=limit
    ):

        analyzed += 1

        try:

            job = JobRanker.load_json(path)

            document = build_document(job)

            if not document.strip():

                skipped += 1
                continue

            documents.append(document)

            metadata.append({
                "job_id": job.get("job_id"),
                "job_title": job.get(
                    "job_title", ""
                ),
                "company": job.get("company"),
                "language": job.get(
                    "language", "unknown"
                ),
                "source_path": str(
                    path.relative_to(ROOT_DIR)
                )
            })

        except Exception as error:

            failed += 1

            if failed <= 10:

                print(
                    f"Error reading {path.name}: "
                    f"{error}"
                )

        if analyzed % 10000 == 0:

            print(
                f"Loaded: {analyzed} | "
                f"Eligible: {len(documents)} | "
                f"Failed: {failed}"
            )

    if not documents:

        raise RuntimeError(
            "No eligible job documents found"
        )

    loading_time = (
        time.perf_counter() - start_time
    )

    matcher = TfidfMatcher(
        config=TfidfConfig(
            max_features=max_features,
            min_df=min_df
        )
    )

    print(
        f"\nBuilding TF-IDF matrix "
        f"for {len(documents)} documents..."
    )

    vectorization_start = time.perf_counter()

    matcher.fit(
        documents,
        metadata
    )

    vectorization_time = (
        time.perf_counter() - vectorization_start
    )

    print("Saving TF-IDF index...")

    matcher.save(index_dir)

    summary = {
        "algorithm": "tfidf",
        "analyzed_jobs": analyzed,
        "successful": len(documents),
        "skipped": skipped,
        "failed": failed,
        **matcher.get_statistics(),
        "max_features": max_features,
        "min_df": min_df,
        "loading_time": round(
            loading_time, 3
        ),
        "vectorization_time": round(
            vectorization_time, 3
        ),
        "execution_time": round(
            time.perf_counter() - start_time,
            3
        )
    }

    report_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    serialized = json.dumps(
        summary,
        indent=4
    )

    (
        index_dir / "index_summary.json"
    ).write_text(
        serialized,
        encoding="utf-8"
    )

    (
        report_dir / "tfidf_index_summary.json"
    ).write_text(
        serialized,
        encoding="utf-8"
    )

    print("\nTF-IDF INDEX SUMMARY")

    print(serialized)

    print(
        f"\nIndex saved to: {index_dir}"
    )

    return summary


def main():

    parser = argparse.ArgumentParser(
        description="Build persistent TF-IDF index"
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None
    )

    parser.add_argument(
        "--max-features",
        type=int,
        default=100_000
    )

    parser.add_argument(
        "--min-df",
        type=int,
        default=2
    )

    args = parser.parse_args()

    if args.limit is not None and args.limit < 2:

        parser.error(
            "--limit must be at least 2"
        )

    if args.max_features <= 0:

        parser.error(
            "--max-features must be positive"
        )

    if args.min_df <= 0:

        parser.error(
            "--min-df must be positive"
        )

    build_index(
        limit=args.limit,
        max_features=args.max_features,
        min_df=args.min_df
    )


if __name__ == "__main__":
    main()
