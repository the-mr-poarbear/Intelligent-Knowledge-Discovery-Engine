"""Dense semantic retriever backed by VectorStore (Qdrant)."""

from __future__ import annotations

from lkde.infrastructure.storage.qdrant.store import collection_name_for_profile
from lkde.ports.retrieval import CandidateHit, RetrievalFilters
from lkde.ports.vector_store import VectorStore


class DenseRetriever:
    def __init__(self, vector_store: VectorStore, profile_id: str) -> None:
        self._vectors = vector_store
        self._profile_id = profile_id

    @property
    def name(self) -> str:
        return "dense"

    def set_profile_id(self, profile_id: str) -> None:
        self._profile_id = profile_id

    def retrieve(
        self,
        query: str,
        *,
        limit: int,
        filters: RetrievalFilters,
        query_vector: list[float] | None = None,
    ) -> list[CandidateHit]:
        del query
        if query_vector is None:
            return []
        collection = collection_name_for_profile(self._profile_id)
        hits = self._vectors.search(
            collection,
            query_vector,
            limit=max(1, limit),
            filters=filters.to_qdrant_dict(),
        )
        return [
            CandidateHit(
                chunk_id=h.point_id,
                document_id=str(h.payload.get("document_id", "")),
                score=float(h.score),
                rank=idx,
                retriever=self.name,
                breakdown={"dense": {"rank": idx, "score": round(float(h.score), 5)}},
            )
            for idx, h in enumerate(hits, start=1)
        ]
