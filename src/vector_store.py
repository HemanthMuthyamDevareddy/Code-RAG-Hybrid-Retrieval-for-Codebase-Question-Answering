"""Qdrant vector store wrapper — local/embedded mode (§1, §3).

Uses QdrantClient(path=...) for embedded mode — no server to run.
"""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    PointStruct,
    VectorParams,
    Filter,
    FieldCondition,
    MatchValue,
    MultiVectorConfig,
    MultiVectorComparator,
)

from src.config import VectorStoreConfig

logger = logging.getLogger(__name__)


@dataclass
class VectorSearchResult:
    """A single vector search result."""
    chunk_id: str
    score: float
    payload: dict


class VectorStore:
    """Qdrant vector store for code chunks."""

    def __init__(self, cfg: VectorStoreConfig, dimensions: int) -> None:
        self._cfg = cfg
        self._dimensions = dimensions
        self._client: QdrantClient | None = None

    def _get_client(self) -> QdrantClient:
        if self._client is None:
            logger.info(f"Opening Qdrant at {self._cfg.path}")
            self._client = QdrantClient(path=self._cfg.path)
            self._ensure_collection()
        return self._client

    def _ensure_collection(self) -> None:
        """Create the collection if it doesn't exist."""
        client = self._client
        collections = [c.name for c in client.get_collections().collections]
        if self._cfg.collection_name not in collections:
            logger.info(f"Creating collection: {self._cfg.collection_name}")
            
            # Check if this is ColBERT
            # Wait, the VectorStore doesn't know the provider directly, but we can check dimensions
            # ColBERT uses 128
            is_colbert = self._dimensions == 128
            
            vectors_config = VectorParams(
                size=self._dimensions,
                distance=Distance.COSINE,
                multivector_config=MultiVectorConfig(
                    comparator=MultiVectorComparator.MAX_SIM
                ) if is_colbert else None
            )
            
            client.create_collection(
                collection_name=self._cfg.collection_name,
                vectors_config=vectors_config,
            )

    def upsert_chunks(
        self,
        chunk_ids: list[str],
        embeddings: list[list[float]],
        payloads: list[dict],
    ) -> None:
        """Batch upsert chunks with their embeddings and payloads."""
        client = self._get_client()
        points = []
        for cid, emb, payload in zip(chunk_ids, embeddings, payloads):
            point_id = str(uuid.uuid5(uuid.NAMESPACE_URL, cid))
            points.append(PointStruct(
                id=point_id,
                vector=emb,
                payload={"chunk_id": cid, **payload},
            ))

        # Upsert in batches of 100
        batch_size = 100
        for i in range(0, len(points), batch_size):
            batch = points[i:i + batch_size]
            client.upsert(
                collection_name=self._cfg.collection_name,
                points=batch,
            )
        logger.info(f"Upserted {len(points)} vectors")

    def delete_by_file(self, file_path: str) -> None:
        """Delete all vectors associated with a specific file (for incremental updates)."""
        client = self._get_client()
        try:
            client.delete(
                collection_name=self._cfg.collection_name,
                points_selector=Filter(
                    must=[
                        FieldCondition(
                            key="file_path",
                            match=MatchValue(value=file_path),
                        )
                    ]
                ),
            )
            logger.info(f"Deleted vectors for file: {file_path}")
        except Exception as e:
            logger.warning(f"Failed to delete vectors for {file_path}: {e}")

    def delete_by_chunk_ids(self, chunk_ids: list[str]) -> None:
        """Delete specific points by their chunk IDs."""
        if not chunk_ids:
            return
        client = self._get_client()
        point_ids = [str(uuid.uuid5(uuid.NAMESPACE_URL, cid)) for cid in chunk_ids]
        try:
            client.delete(
                collection_name=self._cfg.collection_name,
                points_selector=point_ids,
            )
            logger.info(f"Deleted {len(point_ids)} vectors")
        except Exception as e:
            logger.warning(f"Failed to delete vectors by chunk IDs: {e}")

    def search(
        self,
        query_vector: list[float],
        top_k: int = 10,
        file_path_filter: str | None = None,
    ) -> list[VectorSearchResult]:
        """Search for similar vectors."""
        client = self._get_client()

        query_filter = None
        if file_path_filter:
            query_filter = Filter(
                must=[
                    FieldCondition(
                        key="file_path",
                        match=MatchValue(value=file_path_filter),
                    )
                ]
            )

        results = client.query_points(
            collection_name=self._cfg.collection_name,
            query=query_vector,
            limit=top_k,
            query_filter=query_filter,
        )

        return [
            VectorSearchResult(
                chunk_id=(r.payload or {}).get("chunk_id", ""),
                score=r.score,
                payload=r.payload or {},
            )
            for r in results.points
        ]

    def delete_collection(self) -> None:
        """Delete the collection (for re-ingestion)."""
        client = self._get_client()
        try:
            client.delete_collection(self._cfg.collection_name)
            logger.info(f"Deleted collection: {self._cfg.collection_name}")
        except Exception:
            pass  # Collection may not exist
        self._ensure_collection()

    def close(self) -> None:
        """Close the client."""
        if self._client is not None:
            self._client.close()
            self._client = None
