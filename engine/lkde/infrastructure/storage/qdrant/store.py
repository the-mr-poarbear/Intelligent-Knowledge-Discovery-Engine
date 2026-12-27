"""Embedded Qdrant local-mode vector store adapter."""

from __future__ import annotations

import logging
import re
import threading
from pathlib import Path
from typing import Any

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchAny,
    MatchValue,
    PointStruct,
    Range,
    VectorParams,
)

from lkde.ports.vector_store import VectorPoint, VectorSearchHit

logger = logging.getLogger("lkde.qdrant")

_UPSERT_BATCH = 128


def collection_name_for_profile(profile_id: str) -> str:
    """Convert 'bge-m3:1024:v1' into 'chunks__bge_m3__1024__v1'."""
    parts = [re.sub(r"[^a-z0-9]+", "_", p.lower()).strip("_") for p in profile_id.split(":")]
    return "chunks__" + "__".join(p for p in parts if p)


class QdrantLocalVectorStore:
    """Owns an embedded Qdrant directory under a process-local lock."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._client = QdrantClient(path=str(self.path))

    def ensure_collection(self, collection: str, dimension: int) -> None:
        with self._lock:
            existing = {c.name for c in self._client.get_collections().collections}
            if collection in existing:
                return
            self._client.create_collection(
                collection_name=collection,
                vectors_config=VectorParams(size=dimension, distance=Distance.COSINE),
            )
            # Note: local embedded Qdrant ignores non-text payload indexes; add them here
            # only if migrating this adapter to a standalone Qdrant server.
            logger.info(
                "Created Qdrant collection",
                extra={"collection": collection, "dimension": dimension},
            )

    def upsert(self, collection: str, points: list[VectorPoint]) -> None:
        if not points:
            return
        with self._lock:
            for start in range(0, len(points), _UPSERT_BATCH):
                batch = points[start : start + _UPSERT_BATCH]
                self._client.upsert(
                    collection_name=collection,
                    points=[
                        PointStruct(id=p.point_id, vector=p.vector, payload=p.payload)
                        for p in batch
                    ],
                    wait=True,
                )

    def delete_document(
        self,
        collection: str,
        document_id: str,
        *,
        exclude_version: int | None = None,
    ) -> None:
        with self._lock:
            if not self._collection_exists(collection):
                return
            must = [FieldCondition(key="document_id", match=MatchValue(value=document_id))]
            must_not = (
                [FieldCondition(key="version", match=MatchValue(value=exclude_version))]
                if exclude_version is not None
                else None
            )
            self._client.delete(
                collection_name=collection,
                points_selector=Filter(must=must, must_not=must_not),
                wait=True,
            )

    def delete_folder(self, collection: str, folder_id: str) -> None:
        with self._lock:
            if not self._collection_exists(collection):
                return
            self._client.delete(
                collection_name=collection,
                points_selector=Filter(
                    must=[FieldCondition(key="folder_id", match=MatchValue(value=folder_id))]
                ),
                wait=True,
            )

    def count(self, collection: str) -> int:
        with self._lock:
            if not self._collection_exists(collection):
                return 0
            return int(self._client.count(collection_name=collection, exact=True).count)

    def list_point_doc_versions(self, collection: str, *, batch_size: int = 256) -> list[tuple[str, str, int]]:
        """Scroll (point_id, document_id, version) tuples for consistency verification."""
        with self._lock:
            if not self._collection_exists(collection):
                return []
            out: list[tuple[str, str, int]] = []
            offset: Any = None
            while True:
                records, offset = self._client.scroll(
                    collection_name=collection,
                    limit=batch_size,
                    offset=offset,
                    with_payload=True,
                    with_vectors=False,
                )
                for rec in records:
                    payload = dict(rec.payload or {})
                    out.append(
                        (
                            str(rec.id),
                            str(payload.get("document_id", "")),
                            int(payload.get("version", -1)),
                        )
                    )
                if offset is None or not records:
                    break
            return out

    def delete_point_ids(self, collection: str, point_ids: list[str]) -> None:
        if not point_ids:
            return
        with self._lock:
            if not self._collection_exists(collection):
                return
            for start in range(0, len(point_ids), _UPSERT_BATCH):
                batch = point_ids[start : start + _UPSERT_BATCH]
                self._client.delete(
                    collection_name=collection,
                    points_selector=batch,
                    wait=True,
                )

    def drop_collection(self, collection: str) -> None:
        with self._lock:
            if self._collection_exists(collection):
                self._client.delete_collection(collection_name=collection)

    def search(
        self,
        collection: str,
        query_vector: list[float],
        *,
        limit: int = 20,
        filters: dict[str, Any] | None = None,
    ) -> list[VectorSearchHit]:
        with self._lock:
            if not self._collection_exists(collection):
                return []
            q_filter = _build_filter(filters)
            response = self._client.query_points(
                collection_name=collection,
                query=query_vector,
                query_filter=q_filter,
                limit=limit,
                with_payload=True,
            )
            return [
                VectorSearchHit(
                    point_id=str(pt.id),
                    score=float(pt.score),
                    payload=dict(pt.payload or {}),
                )
                for pt in response.points
            ]

    def close(self) -> None:
        with self._lock:
            try:
                self._client.close()
            except Exception:
                pass

    def _collection_exists(self, collection: str) -> bool:
        existing = {c.name for c in self._client.get_collections().collections}
        return collection in existing


def _build_filter(filters: dict[str, Any] | None) -> Filter | None:
    if not filters:
        return None
    must: list[FieldCondition] = []
    folder_ids = filters.get("folder_ids")
    if folder_ids:
        must.append(FieldCondition(key="folder_id", match=MatchAny(any=list(folder_ids))))
    file_exts = filters.get("file_exts")
    if file_exts:
        must.append(FieldCondition(key="file_ext", match=MatchAny(any=[e.lower() for e in file_exts])))
    modified_after = filters.get("modified_after_ts")
    modified_before = filters.get("modified_before_ts")
    if modified_after is not None or modified_before is not None:
        must.append(
            FieldCondition(
                key="modified_at_ts",
                range=Range(gte=modified_after, lte=modified_before),
            )
        )
    return Filter(must=must) if must else None
