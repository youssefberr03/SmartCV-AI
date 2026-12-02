
import argparse
import json
import time

from pathlib import Path
from dataclasses import asdict, replace

import numpy as np

from .transformer_models import (
    TransformerConfig
)

from .transformer_matcher import (
    TransformerMatcher
)

from .job_ranker import JobRanker

from .build_tfidf_index import (
    build_document
)


ROOT_DIR = Path(__file__).resolve().parents[2]

INDEX_DIR = (
    ROOT_DIR
    / "data/processed/indexes/transformer"
)

REPORT_DIR = (
    ROOT_DIR
    / "reports/matching/transformer"
)


def build_index(
    limit=None,
    device="cpu",
    batch_size=32,
    document_batch_size=64
):

    if document_batch_size <= 0:

        raise ValueError(
            "document_batch_size must be positive"
        )

    start_time = time.perf_counter()

    config = TransformerConfig(
        device=device,
        batch_size=batch_size
    )

    index_dir = INDEX_DIR
    report_dir = REPORT_DIR

    if limit is not None:

        index_dir = (
            INDEX_DIR / f"sample_{limit}"
        )

        report_dir = (
            REPORT_DIR / f"sample_{limit}"
        )

    index_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    # Remove the old manifest before overwriting
    # an index so an incomplete build is not loaded.
    manifest_path = (
        index_dir / "manifest.json"
    )

    if manifest_path.exists():

        manifest_path.unlink()

    print("Loading Transformer model...")

    model_start = time.perf_counter()

    matcher = TransformerMatcher(
        config=config
    )

    model_loading_time = (
        time.perf_counter()
        - model_start
    )

    print("Reading job index...")

    job_paths = list(
        JobRanker.iter_jobs(
            limit=limit
        )
    )

    total = len(job_paths)

    if total == 0:

        raise RuntimeError(
            "No job documents found"
        )

    temporary_path = (
        index_dir
        / "job_vectors_building.npy"
    )

    matrix = np.lib.format.open_memmap(
        temporary_path,

        mode="w+",

        dtype=np.float32,

        shape=(
            total,
            matcher.vector_size
        )
    )

    metadata = []

    documents_batch = []

    metadata_batch = []

    successful = 0

    skipped = 0

    failed = 0

    print(
        f"Encoding {total} job documents..."
    )

    encoding_start = time.perf_counter()

    def flush_batch():

        nonlocal successful

        if not documents_batch:

            return

        vectors = matcher.embed_documents(
            documents_batch
        )

        end = (
            successful + len(vectors)
        )

        matrix[
            successful:end
        ] = vectors

        metadata.extend(
            metadata_batch
        )

        successful = end

        documents_batch.clear()

        metadata_batch.clear()

    for index, path in enumerate(
        job_paths,
        start=1
    ):

        try:

            job = JobRanker.load_json(path)

            document = build_document(job)

            if not document.strip():

                skipped += 1

            else:

                job_metadata = {
                    "job_id":
                        job.get("job_id"),

                    "job_title":
                        job.get("job_title", ""),

                    "company":
                        job.get("company"),

                    "language":
                        job.get(
                            "language",
                            "unknown"
                        ),

                    "source_path": str(
                        path.relative_to(ROOT_DIR)
                    )
                }

                documents_batch.append(
                    document
                )

                metadata_batch.append(
                    job_metadata
                )

        except Exception as error:

            failed += 1

            if failed <= 10:

                print(
                    f"Error reading {path.name}: "
                    f"{error}"
                )

        if (
            len(documents_batch)
            >= document_batch_size
        ):

            flush_batch()

        if index % 1000 == 0:

            elapsed = (
                time.perf_counter()
                - encoding_start
            )

            rate = (
                index / elapsed
                if elapsed > 0
                else 0
            )

            print(
                f"[{index}/{total}] "
                f"Encoded: {successful} | "
                f"Skipped: {skipped} | "
                f"Failed: {failed} | "
                f"Rate: {rate:.2f} jobs/s"
            )

    flush_batch()

    if successful == 0:

        raise RuntimeError(
            "No documents could be encoded"
        )

    matrix.flush()

    final_path = (
        index_dir / "job_vectors.npy"
    )

    # Compact the matrix if any jobs were skipped.
    if successful != total:

        compact_matrix = (
            np.lib.format.open_memmap(
                final_path,

                mode="w+",

                dtype=np.float32,

                shape=(
                    successful,
                    matcher.vector_size
                )
            )
        )

        for start in range(
            0,
            successful,
            4096
        ):

            end = min(
                start + 4096,
                successful
            )

            compact_matrix[start:end] = (
                matrix[start:end]
            )

        compact_matrix.flush()

        del compact_matrix

        del matrix

        temporary_path.unlink()

    else:

        del matrix

        temporary_path.replace(
            final_path
        )

    vectors = np.load(
        final_path,
        mmap_mode="r",
        allow_pickle=False
    )

    matcher.set_index(
        vectors,
        metadata
    )

    encoding_time = (
        time.perf_counter()
        - encoding_start
    )

    print("Saving Transformer index...")

    matcher.save(
        index_dir,
        save_vectors=False
    )

    summary = {
        "algorithm":
            "sentence_transformer",

        "analyzed_jobs":
            total,

        "successful":
            successful,

        "skipped":
            skipped,

        "failed":
            failed,

        "config":
            asdict(config),

        **matcher.get_statistics(),

        "model_loading_time": round(
            model_loading_time,
            3
        ),

        "encoding_time": round(
            encoding_time,
            3
        ),

        "jobs_per_second": round(
            successful / encoding_time,
            3
        ),

        "execution_time": round(
            time.perf_counter()
            - start_time,
            3
        )
    }

    serialized = json.dumps(
        summary,
        indent=4
    )

    report_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    (
        index_dir / "index_summary.json"
    ).write_text(
        serialized,
        encoding="utf-8"
    )

    (
        report_dir
        / "transformer_index_summary.json"
    ).write_text(
        serialized,
        encoding="utf-8"
    )

    print("\nTRANSFORMER INDEX SUMMARY")

    print(serialized)

    print(
        f"\nIndex saved to: {index_dir}"
    )

    return summary


def main():

    parser = argparse.ArgumentParser(
        description="Build Sentence Transformer index"
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None
    )

    parser.add_argument(
        "--device",
        choices=["cpu", "cuda"],
        default="cpu"
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=32
    )

    parser.add_argument(
        "--document-batch-size",
        type=int,
        default=64
    )

    args = parser.parse_args()

    if args.limit is not None and args.limit <= 0:

        parser.error(
            "--limit must be positive"
        )

    if (
        args.batch_size <= 0
        or args.document_batch_size <= 0
    ):

        parser.error(
            "Batch sizes must be positive"
        )

    build_index(
        limit=args.limit,
        device=args.device,
        batch_size=args.batch_size,
        document_batch_size=(
            args.document_batch_size
        )
    )


if __name__ == "__main__":
    main()
