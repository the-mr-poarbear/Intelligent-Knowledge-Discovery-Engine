"""Vector store port so Qdrant can be replaced or rebuilt cleanly."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol


@dataclass(frozen=True, slots=True)
class VectorPoint:
    point_id: str
    vector: list[float]
    payload: dict[str, Any]


@dataclass(frozen=True, slots=True)
class VectorSearchHit:
    point_id: str
    score: float
    payload: dict[str, Any]


class VectorStore(Protocol):
    """Local persistent vector storage abstraction."""

    def ensure_collection(self, collection: str, dimension: int) -> None: ...

    def upsert(self, collection: str, points: list[VectorPoint]) -> None: ...

    def delete_document(
        self,
        collection: str,
        document_id: str,
        *,
        exclude_version: int | None = None,
    ) -> None: ...

    def delete_folder(self, collection: str, folder_id: str) -> None: ...

    def count(self, collection: str) -> int: ...

    def drop_collection(self, collection: str) -> None: ...

    def search(
        self,
        collection: str,
        query_vector: list[float],
        *,
        limit: int = 20,
        filters: dict[str, Any] | None = None,
    ) -> list[VectorSearchHit]: ...

    def close(self) -> None: ...
