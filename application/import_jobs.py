
import argparse
import json
import time

from pathlib import Path

from .database import (
    Database,
    ROOT_DIR
)

from .repositories import JobRepository


METADATA_PATH = (
    ROOT_DIR
    / "data/processed/indexes/transformer"
    / "job_metadata.json"
)


def import_jobs(
    batch_size=500,
    limit=None
):

    if batch_size <= 0:

        raise ValueError(
            "Batch size must be positive"
        )

    if limit is not None and limit <= 0:

        raise ValueError(
            "Limit must be positive"
        )

    start_time = time.perf_counter()

    database = Database()

    database.initialize()

    repository = JobRepository(database)

    metadata = json.loads(
        METADATA_PATH.read_text(
            encoding="utf-8"
        )
    )

    if limit is not None:

        metadata = metadata[:limit]

    total = len(metadata)

    successful = 0

    failed = 0

    batch = []

    jobs_root = (
        ROOT_DIR / "data/processed/jobs"
    ).resolve()

    def flush_batch():

        nonlocal successful

        if not batch:

            return

        repository.save_many(batch)

        successful += len(batch)

        batch.clear()

    print(
        f"Importing {total} jobs into SQLite..."
    )

    for position, item in enumerate(
        metadata,
        start=1
    ):

        try:

            path = (
                ROOT_DIR
                / item["source_path"]
            ).resolve()

            if not path.is_relative_to(
                jobs_root
            ):

                raise ValueError(
                    "Invalid job source path"
                )

            job = json.loads(
                path.read_text(
                    encoding="utf-8"
                )
            )

            batch.append({

                "job_id": item.get("job_id"),

                "job_title": item.get(
                    "job_title", ""
                ),

                "company": item.get("company"),

                "language": item.get(
                    "language", "unknown"
                ),

                "source_path": (
                    path.relative_to(ROOT_DIR)
                    .as_posix()
                ),

                "profile": job
            })

        except Exception as error:

            failed += 1

            if failed <= 10:

                print(
                    f"Import error: {error}"
                )

        if len(batch) >= batch_size:

            flush_batch()

        if position % 5000 == 0:

            print(
                f"[{position}/{total}] "
                f"Imported: {successful} | "
                f"Failed: {failed}"
            )

    flush_batch()

    summary = {
        "analyzed": total,

        "successful": successful,

        "failed": failed,

        "database_jobs": repository.count(),

        "execution_time_s": round(
            time.perf_counter() - start_time,
            3
        ),

        "status": (
            "success"
            if failed == 0
            else "partial"
        )
    }

    print("\nSQLITE IMPORT SUMMARY")

    print(
        json.dumps(
            summary,
            indent=4
        )
    )

    return summary


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--batch-size",
        type=int,
        default=500
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None
    )

    args = parser.parse_args()

    import_jobs(
        batch_size=args.batch_size,
        limit=args.limit
    )
