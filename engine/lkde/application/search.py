"""Search orchestrator: composes independent retrievers, RRF fusion, reranking, and formatting."""

from __future__ import annotations

import logging
import time
import uuid
from dataclasses import asdict, dataclass
from typing import Any

from lkde.infrastructure.retrieval.bm25 import Bm25KeywordRetriever
from lkde.infrastructure.retrieval.dense import DenseRetriever
from lkde.infrastructure.retrieval.formatter import ResultFormatter
from lkde.infrastructure.retrieval.query_embedder import QueryEmbedder
from lkde.infrastructure.retrieval.reranker import NoOpReranker
from lkde.infrastructure.retrieval.rrf import ReciprocalRankFusion
from lkde.infrastructure.storage.sqlite.connection import SqliteDatabase
from lkde.ports.retrieval import CandidateHit, Reranker, RetrievalFilters, Retriever

logger = logging.getLogger("lkde.search")

VALID_MODES = frozenset({"hybrid", "dense", "keyword"})


@dataclass(slots=True)
class RetrievalConfig:
    default_mode: str = "hybrid"
    rrf_k: int = 60
    dense_weight: float = 1.0
    keyword_weight: float = 1.0
    use_reranker: bool = False
    candidate_multiplier: int = 3

    @classmethod
    def from_dict(cls, raw: dict[str, Any] | None) -> RetrievalConfig:
        if not raw:
            return cls()
        mode = str(raw.get("default_mode", "hybrid")).lower()
        if mode not in VALID_MODES:
            mode = "hybrid"
        return cls(
            default_mode=mode,
            rrf_k=max(1, min(int(raw.get("rrf_k", 60)), 500)),
            dense_weight=max(0.0, min(float(raw.get("dense_weight", 1.0)), 10.0)),
            keyword_weight=max(0.0, min(float(raw.get("keyword_weight", 1.0)), 10.0)),
            use_reranker=bool(raw.get("use_reranker", False)),
            candidate_multiplier=max(1, min(int(raw.get("candidate_multiplier", 3)), 10)),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class SearchService:
    """
    Runs dense, keyword (BM25), or hybrid (RRF) search with optional reranking.

    Additional retrievers (such as a future graph-based retriever) can be registered
    via register_retriever() without modifying fusion, reranking, or formatting.
    """

    def __init__(
        self,
        *,
        db: SqliteDatabase,
        query_embedder: QueryEmbedder,
        dense_retriever: DenseRetriever,
        keyword_retriever: Bm25KeywordRetriever,
        formatter: ResultFormatter,
        reranker: Reranker | None = None,
        config: RetrievalConfig | None = None,
    ) -> None:
        self._db = db
        self._query_embedder = query_embedder
        self._dense = dense_retriever
        self._keyword = keyword_retriever
        self._formatter = formatter
        self._reranker: Reranker = reranker or NoOpReranker()
        self._config = config or RetrievalConfig()
        self._extra_retrievers: dict[str, Retriever] = {}

    def register_retriever(self, retriever: Retriever) -> None:
        self._extra_retrievers[retriever.name] = retriever

    def get_config(self) -> RetrievalConfig:
        return self._config

    def set_config(self, config: RetrievalConfig) -> None:
        self._config = config

    def set_embedding_provider(self, provider: Any) -> None:
        self._query_embedder.set_provider(provider)
        self._dense.set_profile_id(str(provider.profile_id))

    def set_reranker(self, reranker: Reranker) -> None:
        self._reranker = reranker

    def get_facets(self) -> dict[str, Any]:
        with self._db.read() as conn:
            folder_rows = conn.execute(
                """
                SELECT f.folder_id, f.display_name, f.path,
                       COUNT(d.document_id) AS doc_count
                FROM tracked_folders f
                LEFT JOIN documents d
                  ON d.folder_id = f.folder_id AND d.deleted_at IS NULL AND d.status = 'indexed'
                GROUP BY f.folder_id
                ORDER BY f.display_name ASC
                """
            ).fetchall()
            ext_rows = conn.execute(
                """
                SELECT file_ext, COUNT(*) AS cnt
                FROM documents
                WHERE deleted_at IS NULL AND status = 'indexed'
                GROUP BY file_ext
                ORDER BY cnt DESC, file_ext ASC
                """
            ).fetchall()
            date_row = conn.execute(
                """
                SELECT MIN(mtime_ns / 1000000000) AS min_ts,
                       MAX(mtime_ns / 1000000000) AS max_ts
                FROM documents
                WHERE deleted_at IS NULL AND status = 'indexed'
                """
            ).fetchone()
        return {
            "folders": [
                {
                    "folder_id": str(r["folder_id"]),
                    "display_name": str(r["display_name"]),
                    "path": str(r["path"]),
                    "doc_count": int(r["doc_count"]),
                }
                for r in folder_rows
            ],
            "file_exts": [
                {"file_ext": str(r["file_ext"]), "count": int(r["cnt"])} for r in ext_rows
            ],
            "min_modified_ts": int(date_row["min_ts"]) if date_row and date_row["min_ts"] is not None else None,
            "max_modified_ts": int(date_row["max_ts"]) if date_row and date_row["max_ts"] is not None else None,
            "reranker_available": self._reranker.is_available(),
            "reranker_name": self._reranker.name,
            "embedder_available": self._query_embedder.is_available(),
        }

    def search(
        self,
        query: str,
        *,
        mode: str | None = None,
        use_reranker: bool | None = None,
        limit: int = 20,
        filters: RetrievalFilters | None = None,
        rrf_k: int | None = None,
        dense_weight: float | None = None,
        keyword_weight: float | None = None,
    ) -> dict[str, Any]:
        total_start = time.perf_counter()
        cleaned_query = query.strip()
        effective_mode = (mode or self._config.default_mode).lower()
        if effective_mode not in VALID_MODES:
            effective_mode = "hybrid"
        effective_limit = max(1, min(int(limit), 100))
        effective_filters = filters or RetrievalFilters()
        effective_rerank = self._config.use_reranker if use_reranker is None else bool(use_reranker)
        effective_k = self._config.rrf_k if rrf_k is None else max(1, int(rrf_k))
        eff_dense_w = self._config.dense_weight if dense_weight is None else float(dense_weight)
        eff_kw_w = self._config.keyword_weight if keyword_weight is None else float(keyword_weight)

        latencies: dict[str, float] = {
            "embed": 0.0,
            "dense": 0.0,
            "keyword": 0.0,
            "fusion": 0.0,
            "rerank": 0.0,
            "format": 0.0,
            "total": 0.0,
        }
        warnings: list[str] = []

        if not cleaned_query:
            return {
                "query_id": str(uuid.uuid4()),
                "query": query,
                "mode": effective_mode,
                "reranked": False,
                "results": [],
                "total_candidates": 0,
                "latency_ms": latencies,
                "warnings": [],
            }

        # Over-fetch candidates so fusion & reranking have strong headroom.
        candidate_limit = max(effective_limit * self._config.candidate_multiplier, 40)
        ranked_lists: dict[str, list[CandidateHit]] = {}
        query_vector: list[float] | None = None

        # 1. Query embedding + dense retrieval
        if effective_mode in ("hybrid", "dense"):
            if self._query_embedder.is_available():
                try:
                    query_vector, embed_ms = self._query_embedder.embed(cleaned_query)
                    latencies["embed"] = embed_ms
                except Exception as exc:
                    logger.exception("Query embedding failed")
                    warnings.append(f"Query embedding failed: {exc}")
            else:
                warnings.append(
                    "Embedding model not cached locally; semantic search is unavailable."
                )

            if query_vector is not None:
                t0 = time.perf_counter()
                dense_hits = self._dense.retrieve(
                    cleaned_query,
                    limit=candidate_limit,
                    filters=effective_filters,
                    query_vector=query_vector,
                )
                latencies["dense"] = round((time.perf_counter() - t0) * 1000.0, 2)
                ranked_lists["dense"] = dense_hits

        # 2. Keyword retrieval (BM25 via SQLite FTS5)
        if effective_mode in ("hybrid", "keyword"):
            t0 = time.perf_counter()
            kw_hits = self._keyword.retrieve(
                cleaned_query,
                limit=candidate_limit,
                filters=effective_filters,
            )
            latencies["keyword"] = round((time.perf_counter() - t0) * 1000.0, 2)
            ranked_lists["keyword"] = kw_hits

        # Optional future retrievers participate automatically in hybrid mode.
        if effective_mode == "hybrid":
            for name, retriever in self._extra_retrievers.items():
                hits = retriever.retrieve(
                    cleaned_query,
                    limit=candidate_limit,
                    filters=effective_filters,
                    query_vector=query_vector,
                )
                ranked_lists[name] = hits

        total_candidates = len({h.chunk_id for hits in ranked_lists.values() for h in hits})

        # 3. Fusion / selection
        t0 = time.perf_counter()
        if effective_mode == "hybrid" and len(ranked_lists) > 1:
            fusion = ReciprocalRankFusion(k=effective_k)
            candidates = fusion.fuse(
                ranked_lists,
                weights={"dense": eff_dense_w, "keyword": eff_kw_w},
                limit=candidate_limit if effective_rerank else effective_limit,
            )
        elif effective_mode == "dense":
            candidates = ranked_lists.get("dense", [])[
                : candidate_limit if effective_rerank else effective_limit
            ]
        elif effective_mode == "keyword":
            candidates = ranked_lists.get("keyword", [])[
                : candidate_limit if effective_rerank else effective_limit
            ]
        else:
            # Hybrid fallback when only one retriever produced a list (e.g., model missing).
            only_list = next(iter(ranked_lists.values()), [])
            candidates = only_list[: candidate_limit if effective_rerank else effective_limit]
        latencies["fusion"] = round((time.perf_counter() - t0) * 1000.0, 2)

        # 4. Optional second-stage reranking
        reranked = False
        if effective_rerank and candidates:
            if self._reranker.is_available():
                t0 = time.perf_counter()
                texts_by_id = self._formatter.fetch_chunk_texts([c.chunk_id for c in candidates])
                pairs = [(c, texts_by_id[c.chunk_id]) for c in candidates if c.chunk_id in texts_by_id]
                try:
                    candidates = self._reranker.rerank(cleaned_query, pairs, limit=effective_limit)
                    reranked = True
                except Exception as exc:
                    logger.exception("Reranking failed; falling back to fused ranking")
                    warnings.append(f"Reranker failed ({exc}); using pre-rerank order.")
                    candidates = candidates[:effective_limit]
                latencies["rerank"] = round((time.perf_counter() - t0) * 1000.0, 2)
            else:
                warnings.append(
                    "Reranker enabled, but no local cross-encoder model is cached; using pre-rerank order."
                )
                candidates = candidates[:effective_limit]
        else:
            candidates = candidates[:effective_limit]

        # 5. Hydrate & format results strictly from active SQLite chunks
        t0 = time.perf_counter()
        formatted = self._formatter.format_results(cleaned_query, candidates)
        latencies["format"] = round((time.perf_counter() - t0) * 1000.0, 2)
        latencies["total"] = round((time.perf_counter() - total_start) * 1000.0, 2)

        return {
            "query_id": str(uuid.uuid4()),
            "query": cleaned_query,
            "mode": effective_mode,
            "reranked": reranked,
            "results": formatted,
            "total_candidates": total_candidates,
            "latency_ms": latencies,
            "warnings": warnings,
        }
