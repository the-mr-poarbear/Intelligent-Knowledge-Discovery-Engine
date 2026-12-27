"""Result formatting: joins winning chunk IDs against active SQLite records + snippets."""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from typing import Any

from lkde.infrastructure.storage.sqlite.connection import SqliteDatabase
from lkde.ports.retrieval import CandidateHit

_TERM_RE = re.compile(r"[\w\u0600-\u06FF\u200c]+", re.UNICODE)


def build_snippet(text: str, query: str, *, max_len: int = 280) -> str:
    """Extract a clean snippet centered around the first matching query term."""
    clean = " ".join(text.split())
    if len(clean) <= max_len:
        return clean

    lower_text = clean.lower()
    terms = [t.lower() for t in _TERM_RE.findall(query) if len(t) >= 2]
    hit_pos = -1
    for term in terms:
        idx = lower_text.find(term)
        if idx != -1:
            hit_pos = idx
            break

    if hit_pos == -1:
        return clean[:max_len].rstrip() + "…"

    half = max_len // 2
    start = max(0, hit_pos - half // 2)
    end = min(len(clean), start + max_len)
    if start > 0:
        sp = clean.find(" ", start)
        if sp != -1 and sp < hit_pos:
            start = sp + 1
    snippet = clean[start:end].strip()
    if start > 0:
        snippet = "…" + snippet
    if end < len(clean):
        snippet = snippet.rstrip() + "…"
    return snippet


class ResultFormatter:
    """Hydrates CandidateHits strictly from active SQLite chunks (prevents stale vector leaks)."""

    def __init__(self, db: SqliteDatabase) -> None:
        self._db = db

    def fetch_chunk_texts(self, chunk_ids: list[str]) -> dict[str, str]:
        if not chunk_ids:
            return {}
        placeholders = ",".join("?" for _ in chunk_ids)
        with self._db.read() as conn:
            rows = conn.execute(
                f"""
                SELECT c.chunk_id, c.text
                FROM chunks c
                INNER JOIN documents d ON d.document_id = c.document_id
                WHERE c.chunk_id IN ({placeholders})
                  AND c.is_active = 1
                  AND d.deleted_at IS NULL
                  AND d.status = 'indexed'
                """,
                tuple(chunk_ids),
            ).fetchall()
            return {str(r["chunk_id"]): str(r["text"]) for r in rows}

    def fetch_chunk_lengths(self, chunk_ids: list[str]) -> dict[str, int]:
        if not chunk_ids:
            return {}
        placeholders = ",".join("?" for _ in chunk_ids)
        with self._db.read() as conn:
            rows = conn.execute(
                f"""
                SELECT c.chunk_id, c.char_count
                FROM chunks c
                INNER JOIN documents d ON d.document_id = c.document_id
                WHERE c.chunk_id IN ({placeholders})
                  AND c.is_active = 1
                  AND d.deleted_at IS NULL
                  AND d.status = 'indexed'
                """,
                tuple(chunk_ids),
            ).fetchall()
            return {str(r["chunk_id"]): int(r["char_count"]) for r in rows}

    def format_results(self, query: str, hits: list[CandidateHit]) -> list[dict[str, Any]]:
        if not hits:
            return []
        chunk_ids = [h.chunk_id for h in hits]
        placeholders = ",".join("?" for _ in chunk_ids)
        with self._db.read() as conn:
            rows = conn.execute(
                f"""
                SELECT c.chunk_id, c.document_id, c.chunk_index, c.text, c.location_json,
                       c.metadata_json, d.path, d.filename, d.file_ext, d.title,
                       d.folder_id, d.mtime_ns, d.indexed_at
                FROM chunks c
                INNER JOIN documents d ON d.document_id = c.document_id
                WHERE c.chunk_id IN ({placeholders})
                  AND c.is_active = 1
                  AND d.deleted_at IS NULL
                  AND d.status = 'indexed'
                """,
                tuple(chunk_ids),
            ).fetchall()
        by_id = {str(r["chunk_id"]): r for r in rows}

        results: list[dict[str, Any]] = []
        for hit in hits:
            row = by_id.get(hit.chunk_id)
            if row is None:
                # Skip stale pre-cleanup vector hit cleanly.
                continue
            modified_ts = int(row["mtime_ns"]) / 1_000_000_000.0
            modified_iso = datetime.fromtimestamp(modified_ts, tz=timezone.utc).isoformat()
            full_text = str(row["text"])
            results.append(
                {
                    "chunk_id": hit.chunk_id,
                    "document_id": str(row["document_id"]),
                    "folder_id": str(row["folder_id"]),
                    "filename": str(row["filename"]),
                    "title": row["title"],
                    "path": str(row["path"]),
                    "file_ext": str(row["file_ext"]),
                    "chunk_index": int(row["chunk_index"]),
                    "snippet": build_snippet(full_text, query),
                    "text": full_text,
                    "score": round(float(hit.score), 5),
                    "rank": len(results) + 1,
                    "location": json.loads(row["location_json"]),
                    "metadata": json.loads(row["metadata_json"]),
                    "modified_at": modified_iso,
                    "breakdown": hit.breakdown,
                }
            )
        return results
