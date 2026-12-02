
import os

import numpy as np

from qdrant_client import QdrantClient
from qdrant_client import models


class VectorStore:

    COLLECTION_NAME = "smartcv_jobs_v1"

    VECTOR_SIZE = 384

    def __init__(
        self,
        url=None,
        collection_name=None
    ):

        self.url = url or os.getenv(
            "QDRANT_URL",
            "http://localhost:6333"
        )

        self.collection_name = (
            collection_name
            or self.COLLECTION_NAME
        )

        self.client = QdrantClient(
            url=self.url,
            timeout=120
        )

    def collection_exists(self):

        return self.client.collection_exists(
            self.collection_name
        )

    def create_collection(self):

        if self.collection_exists():
            return

        self.client.create_collection(
            collection_name=self.collection_name,

            vectors_config=models.VectorParams(
                size=self.VECTOR_SIZE,
                distance=models.Distance.COSINE,
                on_disk=True
            ),

            hnsw_config=models.HnswConfigDiff(
                m=16,
                ef_construct=100,
                on_disk=True
            ),

            on_disk_payload=True
        )

    def upsert_batch(
        self,
        vectors,
        metadata,
        start_index=0,
        index_fingerprint=None
    ):

        vectors = np.asarray(
            vectors,
            dtype=np.float32
        )

        if vectors.shape != (
            len(metadata),
            self.VECTOR_SIZE
        ):

            raise ValueError(
                "Invalid vector dimensions"
            )

        if not np.all(np.isfinite(vectors)):

            raise ValueError(
                "Non-finite vectors"
            )

        points = []

        for offset, (vector, job) in enumerate(
            zip(vectors, metadata)
        ):

            point_id = start_index + offset

            payload = {
                "job_index": point_id,
                "job_id": job.get("job_id"),
                "job_title": job.get("job_title", ""),
                "company": job.get("company"),
                "language": job.get("language", "unknown"),
                "source_path": job.get("source_path"),
                "index_fingerprint": index_fingerprint
            }

            points.append(
                models.PointStruct(
                    id=point_id,
                    vector=vector.tolist(),
                    payload=payload
                )
            )

        self.client.upsert(
            collection_name=self.collection_name,
            points=points,
            wait=True
        )

    def count(self):

        return self.client.count(
            collection_name=self.collection_name,
            exact=True
        ).count

    def search(
        self,
        query_vector,
        top_k=100,
        language=None,
        exact=False
    ):

        if top_k <= 0:

            raise ValueError(
                "top_k must be positive"
            )

        vector = np.asarray(
            query_vector,
            dtype=np.float32
        )

        if vector.shape != (
            self.VECTOR_SIZE,
        ):

            raise ValueError(
                "Invalid query dimensions"
            )

        if not np.all(np.isfinite(vector)):

            raise ValueError(
                "Invalid query vector"
            )

        if not np.any(vector):

            return []

        query_filter = None

        if language:

            query_filter = models.Filter(
                must=[
                    models.FieldCondition(
                        key="language",
                        match=models.MatchValue(
                            value=language
                        )
                    )
                ]
            )

        response = self.client.query_points(
            collection_name=self.collection_name,

            query=vector.tolist(),

            query_filter=query_filter,

            limit=top_k,

            with_payload=True,

            with_vectors=False,

            search_params=models.SearchParams(
                hnsw_ef=128,
                exact=exact
            )
        )

        return [
            {
                **(point.payload or {}),
                "point_id": point.id,
                "score": float(point.score)
            }
            for point in response.points
        ]

    def get_statistics(self):

        info = self.client.get_collection(
            self.collection_name
        )

        return {
            "collection": self.collection_name,
            "points_count": info.points_count,
            "indexed_vectors_count": (
                info.indexed_vectors_count
            ),
            "status": str(info.status),
            "vector_size": self.VECTOR_SIZE
        }
