
import argparse
import hashlib
import json
import time

from pathlib import Path

import numpy as np

from qdrant_client import models

from .vector_store import VectorStore
from .tfidf_matcher import file_sha256


ROOT_DIR = Path(__file__).resolve().parents[2]

INDEX_DIR = (
    ROOT_DIR / "data/processed/indexes/transformer"
)

REPORT_DIR = (
    ROOT_DIR / "reports/matching/qdrant"
)


def build_database(batch_size=512):

    if batch_size <= 0:
        raise ValueError("Invalid batch size")

    start_time = time.perf_counter()

    manifest = json.loads(
        (INDEX_DIR / "manifest.json").read_text(
            encoding="utf-8"
        )
    )

    for filename in (
        "job_vectors.npy",
        "job_metadata.json"
    ):

        actual = file_sha256(
            INDEX_DIR / filename
        )

        expected = manifest["files"][filename]

        if actual != expected:

            raise ValueError(
                f"Corrupted index file: {filename}"
            )

    fingerprint = hashlib.sha256(
        json.dumps(
            manifest["files"],
            sort_keys=True
        ).encode("utf-8")
    ).hexdigest()

    vectors = np.load(
        INDEX_DIR / "job_vectors.npy",
        mmap_mode="r",
        allow_pickle=False
    )

    metadata = json.loads(
        (INDEX_DIR / "job_metadata.json").read_text(
            encoding="utf-8"
        )
    )

    if vectors.shape != (len(metadata), 384):

        raise ValueError(
            "Vector and metadata mismatch"
        )

    store = VectorStore()

    store.create_collection()

    existing_count = store.count()

    if existing_count:

        points, _ = store.client.scroll(
            collection_name=store.collection_name,
            limit=1,
            with_payload=True,
            with_vectors=False
        )

        existing_fingerprint = (
            points[0].payload.get(
                "index_fingerprint"
            )
        )

        if existing_fingerprint != fingerprint:

            raise RuntimeError(
                "Collection belongs to another index. "
                "Use a new collection version."
            )

    total = len(metadata)

    print(f"Importing {total} vectors into Qdrant...")

    for start in range(0, total, batch_size):

        end = min(start + batch_size, total)

        store.upsert_batch(
            vectors[start:end],
            metadata[start:end],
            start_index=start,
            index_fingerprint=fingerprint
        )

        if (
            start // batch_size % 10 == 0
            or end == total
        ):

            print(
                f"[{end}/{total}] "
                f"Vectors uploaded"
            )

    # Index the language field for filtering.
    store.client.create_payload_index(
        collection_name=store.collection_name,
        field_name="language",
        field_schema=models.PayloadSchemaType.KEYWORD,
        wait=True
    )

    count = store.count()

    if count != total:

        raise RuntimeError(
            f"Expected {total} points, got {count}"
        )

    summary = {
        **store.get_statistics(),

        "expected_points": total,

        "actual_points": count,

        "index_fingerprint": fingerprint,

        "execution_time_s": round(
            time.perf_counter() - start_time,
            3
        ),

        "status": "success"
    }

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    (
        REPORT_DIR / "qdrant_summary.json"
    ).write_text(
        json.dumps(summary, indent=4),
        encoding="utf-8"
    )

    print("\nQDRANT IMPORT SUMMARY")
    print(json.dumps(summary, indent=4))

    return summary


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--batch-size",
        type=int,
        default=512
    )

    args = parser.parse_args()

    build_database(args.batch_size)
