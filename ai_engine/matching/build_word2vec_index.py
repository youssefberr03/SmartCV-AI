
import argparse
import json
import time

from pathlib import Path
from dataclasses import asdict

from .word2vec_models import Word2VecConfig

from .word2vec_matcher import (
    Word2VecMatcher
)

from .job_ranker import JobRanker

from .build_tfidf_index import (
    build_document
)


ROOT_DIR = Path(__file__).resolve().parents[2]

INDEX_DIR = (
    ROOT_DIR / "data/processed/indexes/word2vec"
)

REPORT_DIR = (
    ROOT_DIR / "reports/matching/word2vec"
)


def build_index(
    limit=None,
    vector_size=100,
    epochs=10,
    min_count=5,
    workers=4,
    sg=1
):

    start_time = time.perf_counter()

    config = Word2VecConfig(
        vector_size=vector_size,
        epochs=epochs,
        min_count=min_count,
        workers=workers,
        sg=sg
    )

    matcher = Word2VecMatcher(
        config=config
    )

    documents = []
    metadata = []

    analyzed = 0
    skipped = 0
    failed = 0

    index_dir = INDEX_DIR
    report_dir = REPORT_DIR

    if limit is not None:

        index_dir = (
            INDEX_DIR / f"sample_{limit}"
        )

        report_dir = (
            REPORT_DIR / f"sample_{limit}"
        )

    print("Loading Word2Vec training corpus...")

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
            "No eligible training documents found"
        )

    loading_time = (
        time.perf_counter() - start_time
    )

    print(
        f"\nTraining Word2Vec on "
        f"{len(documents)} documents..."
    )

    training_start = time.perf_counter()

    matcher.fit(
        documents,
        metadata
    )

    training_time = (
        time.perf_counter() - training_start
    )

    documents.clear()

    print("Saving Word2Vec index...")

    matcher.save(index_dir)

    summary = {
        "algorithm": "word2vec",

        "architecture": (
            "skip_gram"
            if config.sg == 1
            else "cbow"
        ),

        "analyzed_jobs": analyzed,

        "successful": len(metadata),

        "skipped": skipped,

        "failed": failed,

        "config": asdict(config),

        **matcher.get_statistics(),

        "loading_time": round(
            loading_time,
            3
        ),

        "training_and_indexing_time": round(
            training_time,
            3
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
        report_dir / "word2vec_index_summary.json"
    ).write_text(
        serialized,
        encoding="utf-8"
    )

    print("\nWORD2VEC INDEX SUMMARY")

    print(serialized)

    print(
        f"\nIndex saved to: {index_dir}"
    )

    return summary


def main():

    parser = argparse.ArgumentParser(
        description="Train Word2Vec and build "
                    "semantic document index"
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None
    )

    parser.add_argument(
        "--vector-size",
        type=int,
        default=100
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=10
    )

    parser.add_argument(
        "--min-count",
        type=int,
        default=5
    )

    parser.add_argument(
        "--workers",
        type=int,
        default=4
    )

    parser.add_argument(
        "--architecture",
        choices=["skipgram", "cbow"],
        default="skipgram"
    )

    args = parser.parse_args()

    if args.limit is not None and args.limit < 2:

        parser.error(
            "--limit must be at least 2"
        )

    try:

        build_index(
            limit=args.limit,
            vector_size=args.vector_size,
            epochs=args.epochs,
            min_count=args.min_count,
            workers=args.workers,
            sg=(
                1
                if args.architecture == "skipgram"
                else 0
            )
        )

    except ValueError as error:

        parser.error(str(error))


if __name__ == "__main__":
    main()
