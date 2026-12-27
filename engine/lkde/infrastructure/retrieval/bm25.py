"""BM25 keyword retriever backed by SQLite FTS5."""

from __future__ import annotations

import re

from lkde.infrastructure.storage.sqlite.connection import SqliteDatabase
from lkde.infrastructure.text.normalize import normalize_for_index
from lkde.ports.retrieval import CandidateHit, RetrievalFilters

_TOKEN_RE = re.compile(r"[\w\u0600-\u06FF\u200c]+", re.UNICODE)


def build_safe_fts_query(raw_query: str) -> str:
    """
    Convert user text into a safe FTS5 MATCH expression.

    Quotes every token so hyphens, punctuation, or literals like 'AND'/'OR'/'NOT'
    never trigger FTS5 syntax errors. Uses prefix matching on tokens >= 3 chars.
    """
    normalized = normalize_for_index(raw_query)
    tokens = [t for t in _TOKEN_RE.findall(normalized) if t.strip("\u200c")]
    if not tokens:
        return ""
    deduped: list[str] = []
    seen: set[str] = set()
    for tok in tokens:
        low = tok.lower()
        if low not in seen:
            seen.add(low)
            deduped.append(tok)
    terms = []
    for tok in deduped[:24]:
        escaped = tok.replace('"', '""')
        terms.append(f'"{escaped}"*' if len(tok) >= 3 else f'"{escaped}"')
    # OR across terms gives recall for natural-language queries; BM25 ranks multi-term hits highest.
    return " OR ".join(terms)


class Bm25KeywordRetriever:
    def __init__(self, db: SqliteDatabase) -> None:
        self._db = db

    @property
    def name(self) -> str:
        return "keyword"

    def retrieve(
        self,
        query: str,
        *,
        limit: int,
        filters: RetrievalFilters,
        query_vector: list[float] | None = None,
    ) -> list[CandidateHit]:
        del query_vector
        match_expr = build_safe_fts_query(query)
        if not match_expr:
            return []

        where_clauses = ["chunks_fts MATCH ?", "d.deleted_at IS NULL", "d.status = 'indexed'"]
        params: list[object] = [match_expr]

        if filters.folder_ids:
            placeholders = ",".join("?" for _ in filters.folder_ids)
            where_clauses.append(f"d.folder_id IN ({placeholders})")
            params.extend(filters.folder_ids)
        if filters.file_exts:
            placeholders = ",".join("?" for _ in filters.file_exts)
            where_clauses.append(f"d.file_ext IN ({placeholders})")
            params.extend(filters.file_exts)
        if filters.modified_after_ts is not None:
            where_clauses.append("(d.mtime_ns / 1000000000) >= ?")
            params.append(filters.modified_after_ts)
        if filters.modified_before_ts is not None:
            where_clauses.append("(d.mtime_ns / 1000000000) <= ?")
            params.append(filters.modified_before_ts)

        sql = f"""
            SELECT chunks_fts.chunk_id,
                   chunks_fts.document_id,
                   bm25(chunks_fts, 0.0, 0.0, 2.0, 1.0) AS raw_bm25
            FROM chunks_fts
            INNER JOIN documents d ON d.document_id = chunks_fts.document_id
            WHERE {' AND '.join(where_clauses)}
            ORDER BY raw_bm25 ASC
            LIMIT ?
        """
        params.append(max(1, limit))

        with self._db.read() as conn:
            rows = conn.execute(sql, tuple(params)).fetchall()

        # SQLite bm25() returns negative scores where lower == better; negate so higher == better.
        hits: list[CandidateHit] = []
        for idx, row in enumerate(rows, start=1):
            score = max(0.0, -float(row["raw_bm25"]))
            hits.append(
                CandidateHit(
                    chunk_id=str(row["chunk_id"]),
                    document_id=str(row["document_id"]),
                    score=score,
                    rank=idx,
                    retriever=self.name,
                    breakdown={"keyword": {"rank": idx, "score": round(score, 5)}},
                )
            )
        return hits
