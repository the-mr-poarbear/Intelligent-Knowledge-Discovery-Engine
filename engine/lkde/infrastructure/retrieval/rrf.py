"""Reciprocal Rank Fusion (RRF) for merging any N ranked retriever lists."""

from __future__ import annotations

from typing import Any

from lkde.ports.retrieval import CandidateHit


class ReciprocalRankFusion:
    """RRF(d) = sum_r ( weight_r / (k + rank_r(d)) )."""

    def __init__(self, k: int = 60) -> None:
        self.k = max(1, int(k))

    def fuse(
        self,
        ranked_lists: dict[str, list[CandidateHit]],
        *,
        weights: dict[str, float] | None = None,
        limit: int = 20,
    ) -> list[CandidateHit]:
        scores: dict[str, float] = {}
        doc_ids: dict[str, str] = {}
        breakdowns: dict[str, dict[str, Any]] = {}
        weight_map = weights or {}

        for retriever_name, hits in ranked_lists.items():
            w = float(weight_map.get(retriever_name, 1.0))
            if w <= 0:
                continue
            for fallback_rank, hit in enumerate(hits, start=1):
                rank = hit.rank if hit.rank > 0 else fallback_rank
                contrib = w / (self.k + rank)
                cid = hit.chunk_id
                scores[cid] = scores.get(cid, 0.0) + contrib
                doc_ids.setdefault(cid, hit.document_id)
                entry = breakdowns.setdefault(cid, {})
                entry[retriever_name] = {
                    "rank": rank,
                    "score": round(hit.score, 5),
                    "rrf": round(contrib, 6),
                }

        ordered = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[: max(1, limit)]
        return [
            CandidateHit(
                chunk_id=cid,
                document_id=doc_ids[cid],
                score=float(score),
                rank=idx,
                retriever="hybrid",
                breakdown=breakdowns[cid],
            )
            for idx, (cid, score) in enumerate(ordered, start=1)
        ]
