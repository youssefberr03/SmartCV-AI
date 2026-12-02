
import argparse
import json
import time

from pathlib import Path

from .bm25_models import BM25Config
from .bm25_matcher import BM25Matcher

from .job_ranker import JobRanker

from .build_tfidf_index import (
    build_document
)


ROOT_DIR = Path(__file__).resolve().parents[2]

INDEX_DIR = (
    ROOT_DIR / "data/processed/indexes/bm25"
)

REPORT_DIR = (
    ROOT_DIR / "reports/matching/bm25"
)


def build_index(
    limit=None,
    k1=1.5,
    b=0.75,
    max_features=100_000,
    min_df=2
):

    start_time = time.perf_counter()

    config = BM25Config(
        k1=k1,
        b=b,
        max_features=max_features,
        min_df=min_df
    )

    matcher = BM25Matcher(config)

    documents = []
    metadata = []

    analyzed = 0
    failed = 0
    skipped = 0

    index_dir = INDEX_DIR
    report_dir = REPORT_DIR

    if limit is not None:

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

            job_metadata = {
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
            }

            documents.append(document)

            metadata.append(job_metadata)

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

    print(
        f"\nBuilding BM25 index "
        f"for {len(documents)} documents..."
    )

    indexing_start = time.perf_counter()

    matcher.fit(
        documents,
        metadata
    )

    indexing_time = (
        time.perf_counter()
        - indexing_start
    )

    # Free the source documents before saving.
    documents.clear()

    print("Saving BM25 index...")

    matcher.save(index_dir)

    summary = {
        "algorithm": "bm25",

        "analyzed_jobs": analyzed,

        "successful": len(metadata),

        "skipped": skipped,

        "failed": failed,

        "k1": k1,

        "b": b,

        "max_features": max_features,

        "min_df": min_df,

        "ngram_range": config.ngram_range,

        **matcher.get_statistics(),

        "loading_time": round(
            loading_time,
            3
        ),

        "indexing_time": round(
            indexing_time,
            3
        ),

        "execution_time": round(
            time.perf_counter()
            - start_time,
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
        report_dir / "bm25_index_summary.json"
    ).write_text(
        serialized,
        encoding="utf-8"
    )

    print("\nBM25 INDEX SUMMARY")

    print(serialized)

    print(
        f"\nIndex saved to: {index_dir}"
    )

    return summary


def main():

    parser = argparse.ArgumentParser(
        description="Build persistent BM25 index"
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None
    )

    parser.add_argument(
        "--k1",
        type=float,
        default=1.5
    )

    parser.add_argument(
        "--b",
        type=float,
        default=0.75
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

    try:

        build_index(
            limit=args.limit,
            k1=args.k1,
            b=args.b,
            max_features=args.max_features,
            min_df=args.min_df
        )

    except ValueError as error:

        parser.error(str(error))


if __name__ == "__main__":
    main()
