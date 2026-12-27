"""Retrieval ports: keep retrievers, fusion, and rerankers independent and swappable."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass(frozen=True, slots=True)
class RetrievalFilters:
    folder_ids: tuple[str, ...] = ()
    file_exts: tuple[str, ...] = ()
    modified_after_ts: int | None = None
    modified_before_ts: int | None = None

    @classmethod
    def from_dict(cls, raw: dict[str, Any] | None) -> RetrievalFilters:
        if not raw:
            return cls()
        folder_ids = tuple(str(x) for x in (raw.get("folder_ids") or ()) if str(x).strip())
        file_exts = tuple(
            (x if str(x).startswith(".") else f".{x}").lower()
            for x in (raw.get("file_exts") or ())
            if str(x).strip()
        )
        after = raw.get("modified_after_ts")
        before = raw.get("modified_before_ts")
        return cls(
            folder_ids=folder_ids,
            file_exts=file_exts,
            modified_after_ts=int(after) if after is not None else None,
            modified_before_ts=int(before) if before is not None else None,
        )

    def to_qdrant_dict(self) -> dict[str, Any]:
        return {
            "folder_ids": list(self.folder_ids),
            "file_exts": list(self.file_exts),
            "modified_after_ts": self.modified_after_ts,
            "modified_before_ts": self.modified_before_ts,
        }


@dataclass(frozen=True, slots=True)
class CandidateHit:
    chunk_id: str
    document_id: str
    score: float
    rank: int
    retriever: str
    breakdown: dict[str, Any] = field(default_factory=dict)


class Retriever(Protocol):
    """Any retrieval strategy (dense, BM25, or future graph retriever) implements this."""

    @property
    def name(self) -> str: ...

    def retrieve(
        self,
        query: str,
        *,
        limit: int,
        filters: RetrievalFilters,
        query_vector: list[float] | None = None,
    ) -> list[CandidateHit]: ...


class FusionStrategy(Protocol):
    def fuse(
        self,
        ranked_lists: dict[str, list[CandidateHit]],
        *,
        weights: dict[str, float] | None = None,
        limit: int = 20,
    ) -> list[CandidateHit]: ...


class Reranker(Protocol):
    @property
    def name(self) -> str: ...

    def is_available(self) -> bool: ...

    def rerank(
        self,
        query: str,
        candidates: list[tuple[CandidateHit, str]],
        *,
        limit: int,
    ) -> list[CandidateHit]: ...
