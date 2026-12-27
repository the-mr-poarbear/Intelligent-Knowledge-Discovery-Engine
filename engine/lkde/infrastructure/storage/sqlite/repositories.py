"""SQLite repositories for folders, documents, chunks, FTS5, jobs, and events."""

from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from lkde.domain.models import (
    ChunkDraft,
    DocumentRecord,
    DocumentStatus,
    FolderOptions,
    JobStatus,
    TrackedFolder,
)
from lkde.infrastructure.storage.sqlite.connection import SqliteDatabase

DEFAULT_EXTENSIONS: tuple[str, ...] = (".pdf", ".docx", ".md", ".txt")
DEFAULT_EXCLUDE_GLOBS: tuple[str, ...] = (
    "**/node_modules/**",
    "**/.git/**",
    "**/__pycache__/**",
    "**/~$*",
    "**/*.tmp",
    "**/*.part",
)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def normalize_path_and_key(raw_path: str | Path) -> tuple[str, str]:
    resolved = str(Path(raw_path).expanduser().resolve())
    return resolved, resolved.lower()


def deterministic_chunk_id(
    document_id: str, version: int, chunk_index: int, text_hash: str
) -> str:
    return str(
        uuid.uuid5(
            uuid.NAMESPACE_URL,
            f"lkde:{document_id}:v{version}:i{chunk_index}:{text_hash}",
        )
    )


def _row_to_folder(row: sqlite3.Row) -> TrackedFolder:
    return TrackedFolder(
        folder_id=str(row["folder_id"]),
        path=str(row["path"]),
        path_key=str(row["path_key"]),
        display_name=str(row["display_name"]),
        extensions=tuple(json.loads(row["extensions_json"])),
        exclude_globs=tuple(json.loads(row["exclude_globs"])),
        options=FolderOptions.from_dict(json.loads(row["options_json"])),
        is_enabled=bool(row["is_enabled"]),
        last_scan_at=row["last_scan_at"],
        created_at=str(row["created_at"]),
        updated_at=str(row["updated_at"]),
    )


def _row_to_document(row: sqlite3.Row) -> DocumentRecord:
    return DocumentRecord(
        document_id=str(row["document_id"]),
        folder_id=str(row["folder_id"]),
        path=str(row["path"]),
        path_key=str(row["path_key"]),
        filename=str(row["filename"]),
        file_ext=str(row["file_ext"]),
        file_size=int(row["file_size"]),
        mtime_ns=int(row["mtime_ns"]),
        os_file_id=row["os_file_id"],
        content_hash=row["content_hash"],
        title=row["title"],
        page_count=row["page_count"],
        status=str(row["status"]),
        active_version=int(row["active_version"]),
        chunk_count=int(row["chunk_count"]),
        parser_name=row["parser_name"],
        embedding_profile=row["embedding_profile"],
        error_code=row["error_code"],
        error_message=row["error_message"],
        retry_count=int(row["retry_count"]),
        last_seen_at=str(row["last_seen_at"]),
        indexed_at=row["indexed_at"],
        deleted_at=row["deleted_at"],
        created_at=str(row["created_at"]),
        updated_at=str(row["updated_at"]),
    )


class FolderRepository:
    def __init__(self, db: SqliteDatabase) -> None:
        self._db = db

    def list_folders(self) -> list[dict[str, Any]]:
        with self._db.read() as conn:
            rows = conn.execute(
                """
                SELECT f.*,
                       COALESCE(SUM(CASE WHEN d.status IN ('indexed','empty_text') THEN 1 ELSE 0 END), 0) AS indexed_docs,
                       COALESCE(SUM(CASE WHEN d.status = 'failed' THEN 1 ELSE 0 END), 0) AS failed_docs,
                       COALESCE(SUM(CASE WHEN d.status IN ('pending','modified','indexing') THEN 1 ELSE 0 END), 0) AS pending_docs,
                       COALESCE(SUM(CASE WHEN d.status = 'indexed' THEN d.chunk_count ELSE 0 END), 0) AS total_chunks
                FROM tracked_folders f
                LEFT JOIN documents d ON d.folder_id = f.folder_id AND d.deleted_at IS NULL
                GROUP BY f.folder_id
                ORDER BY f.created_at ASC
                """
            ).fetchall()
            out: list[dict[str, Any]] = []
            for r in rows:
                folder = _row_to_folder(r).to_dict()
                folder["stats"] = {
                    "indexed_documents": int(r["indexed_docs"]),
                    "failed_documents": int(r["failed_docs"]),
                    "pending_documents": int(r["pending_docs"]),
                    "total_chunks": int(r["total_chunks"]),
                }
                out.append(folder)
            return out

    def get_folder(self, folder_id: str) -> TrackedFolder | None:
        with self._db.read() as conn:
            row = conn.execute(
                "SELECT * FROM tracked_folders WHERE folder_id = ?", (folder_id,)
            ).fetchone()
            return _row_to_folder(row) if row else None

    def get_by_path(self, raw_path: str) -> TrackedFolder | None:
        _, key = normalize_path_and_key(raw_path)
        with self._db.read() as conn:
            row = conn.execute(
                "SELECT * FROM tracked_folders WHERE path_key = ?", (key,)
            ).fetchone()
            return _row_to_folder(row) if row else None

    def add_folder(
        self,
        raw_path: str,
        *,
        display_name: str | None = None,
        extensions: list[str] | None = None,
        exclude_globs: list[str] | None = None,
        options: dict[str, Any] | None = None,
    ) -> TrackedFolder:
        norm_path, path_key = normalize_path_and_key(raw_path)
        name = (display_name or Path(norm_path).name or norm_path).strip()
        exts = _normalize_extensions(extensions or list(DEFAULT_EXTENSIONS))
        globs = list(exclude_globs) if exclude_globs is not None else list(DEFAULT_EXCLUDE_GLOBS)
        opts = FolderOptions.from_dict(options)
        now = utc_now_iso()
        folder_id = str(uuid.uuid4())

        with self._db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO tracked_folders (
                    folder_id, path, path_key, display_name,
                    extensions_json, exclude_globs, options_json,
                    is_enabled, last_scan_at, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, 1, NULL, ?, ?)
                """,
                (
                    folder_id,
                    norm_path,
                    path_key,
                    name,
                    json.dumps(exts),
                    json.dumps(globs),
                    json.dumps(opts.to_dict()),
                    now,
                    now,
                ),
            )
        return self.get_folder(folder_id)  # type: ignore[return-value]

    def update_folder(
        self,
        folder_id: str,
        *,
        display_name: str | None = None,
        extensions: list[str] | None = None,
        exclude_globs: list[str] | None = None,
        options: dict[str, Any] | None = None,
        is_enabled: bool | None = None,
    ) -> TrackedFolder | None:
        current = self.get_folder(folder_id)
        if current is None:
            return None
        new_name = display_name.strip() if display_name is not None else current.display_name
        new_exts = _normalize_extensions(extensions) if extensions is not None else list(current.extensions)
        new_globs = list(exclude_globs) if exclude_globs is not None else list(current.exclude_globs)
        new_opts = FolderOptions.from_dict({**current.options.to_dict(), **(options or {})})
        new_enabled = 1 if (current.is_enabled if is_enabled is None else is_enabled) else 0
        now = utc_now_iso()

        with self._db.transaction() as conn:
            conn.execute(
                """
                UPDATE tracked_folders
                SET display_name = ?, extensions_json = ?, exclude_globs = ?,
                    options_json = ?, is_enabled = ?, updated_at = ?
                WHERE folder_id = ?
                """,
                (
                    new_name,
                    json.dumps(new_exts),
                    json.dumps(new_globs),
                    json.dumps(new_opts.to_dict()),
                    new_enabled,
                    now,
                    folder_id,
                ),
            )
        return self.get_folder(folder_id)

    def mark_scanned(self, folder_id: str) -> None:
        now = utc_now_iso()
        with self._db.transaction() as conn:
            conn.execute(
                "UPDATE tracked_folders SET last_scan_at = ?, updated_at = ? WHERE folder_id = ?",
                (now, now, folder_id),
            )

    def remove_folder(self, folder_id: str) -> bool:
        with self._db.transaction() as conn:
            # Clean FTS rows for documents belonging to this folder before cascade delete.
            conn.execute(
                """
                DELETE FROM chunks_fts
                WHERE document_id IN (SELECT document_id FROM documents WHERE folder_id = ?)
                """,
                (folder_id,),
            )
            cur = conn.execute(
                "DELETE FROM tracked_folders WHERE folder_id = ?", (folder_id,)
            )
            return cur.rowcount > 0


class DocumentRepository:
    def __init__(self, db: SqliteDatabase) -> None:
        self._db = db

    def list_by_folder(self, folder_id: str) -> list[DocumentRecord]:
        with self._db.read() as conn:
            rows = conn.execute(
                "SELECT * FROM documents WHERE folder_id = ?", (folder_id,)
            ).fetchall()
            return [_row_to_document(r) for r in rows]

    def get_by_id(self, document_id: str) -> DocumentRecord | None:
        with self._db.read() as conn:
            row = conn.execute(
                "SELECT * FROM documents WHERE document_id = ?", (document_id,)
            ).fetchone()
            return _row_to_document(row) if row else None

    def get_by_path_key(self, path_key: str) -> DocumentRecord | None:
        with self._db.read() as conn:
            row = conn.execute(
                "SELECT * FROM documents WHERE path_key = ?", (path_key,)
            ).fetchone()
            return _row_to_document(row) if row else None

    def create_document(
        self,
        *,
        folder_id: str,
        path: str,
        path_key: str,
        file_size: int,
        mtime_ns: int,
        os_file_id: str | None,
        content_hash: str | None,
        status: str = DocumentStatus.PENDING,
    ) -> DocumentRecord:
        p = Path(path)
        now = utc_now_iso()
        doc_id = str(uuid.uuid4())
        with self._db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO documents (
                    document_id, folder_id, path, path_key, filename, file_ext,
                    file_size, mtime_ns, os_file_id, content_hash, status,
                    last_seen_at, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    doc_id,
                    folder_id,
                    path,
                    path_key,
                    p.name,
                    p.suffix.lower(),
                    file_size,
                    mtime_ns,
                    os_file_id,
                    content_hash,
                    str(status),
                    now,
                    now,
                    now,
                ),
            )
        return self.get_by_id(doc_id)  # type: ignore[return-value]

    def apply_rename(
        self,
        document_id: str,
        *,
        new_path: str,
        new_path_key: str,
        file_size: int,
        mtime_ns: int,
        os_file_id: str | None,
    ) -> None:
        """Preserve document_id and active chunks across a rename/move."""
        p = Path(new_path)
        now = utc_now_iso()
        with self._db.transaction() as conn:
            conn.execute(
                """
                UPDATE documents
                SET path = ?, path_key = ?, filename = ?, file_ext = ?,
                    file_size = ?, mtime_ns = ?, os_file_id = ?,
                    deleted_at = NULL, last_seen_at = ?, updated_at = ?
                WHERE document_id = ?
                """,
                (
                    new_path,
                    new_path_key,
                    p.name,
                    p.suffix.lower(),
                    file_size,
                    mtime_ns,
                    os_file_id,
                    now,
                    now,
                    document_id,
                ),
            )
            # Keep filename column in FTS synchronized with the renamed file.
            conn.execute(
                "UPDATE chunks_fts SET filename = ? WHERE document_id = ?",
                (p.name, document_id),
            )

    def touch_seen(self, document_id: str, *, file_size: int, mtime_ns: int, os_file_id: str | None) -> None:
        now = utc_now_iso()
        with self._db.transaction() as conn:
            conn.execute(
                """
                UPDATE documents
                SET file_size = ?, mtime_ns = ?, os_file_id = ?,
                    deleted_at = NULL, last_seen_at = ?, updated_at = ?
                WHERE document_id = ?
                """,
                (file_size, mtime_ns, os_file_id, now, now, document_id),
            )

    def mark_status(
        self,
        document_id: str,
        status: str,
        *,
        error_code: str | None = None,
        error_message: str | None = None,
        increment_retry: bool = False,
        deleted: bool = False,
        clear_chunks: bool = False,
    ) -> None:
        now = utc_now_iso()
        with self._db.transaction() as conn:
            if clear_chunks:
                conn.execute("DELETE FROM chunks_fts WHERE document_id = ?", (document_id,))
                conn.execute("DELETE FROM chunks WHERE document_id = ?", (document_id,))
            retry_sql = "retry_count + 1" if increment_retry else "retry_count"
            deleted_val = now if deleted else None
            conn.execute(
                f"""
                UPDATE documents
                SET status = ?,
                    error_code = ?,
                    error_message = ?,
                    retry_count = {retry_sql},
                    chunk_count = CASE WHEN ? THEN 0 ELSE chunk_count END,
                    deleted_at = CASE WHEN ? THEN ? ELSE deleted_at END,
                    updated_at = ?
                WHERE document_id = ?
                """,
                (
                    str(status),
                    error_code,
                    error_message,
                    1 if clear_chunks else 0,
                    1 if deleted else 0,
                    deleted_val,
                    now,
                    document_id,
                ),
            )

    def stage_and_commit_version(
        self,
        *,
        document_id: str,
        filename: str,
        new_version: int,
        content_hash: str,
        file_size: int,
        mtime_ns: int,
        parser_name: str,
        title: str | None,
        page_count: int | None,
        chunks: list[ChunkDraft],
        embedding_profile: str | None = None,
    ) -> int:
        """
        Atomically stage new chunks, swap active_version, and update FTS5.

        Either the entire version commits cleanly or nothing changes on disk.
        """
        now = utc_now_iso()
        status = DocumentStatus.INDEXED if chunks else DocumentStatus.EMPTY_TEXT

        with self._db.transaction() as conn:
            # 1. Remove any leftover staged rows for this same version (idempotent retry).
            conn.execute(
                "DELETE FROM chunks WHERE document_id = ? AND version = ?",
                (document_id, new_version),
            )

            # 2. Insert new chunks as staged (is_active = 0).
            chunk_rows: list[tuple[Any, ...]] = []
            fts_rows: list[tuple[str, str, str, str]] = []
            for draft in chunks:
                cid = deterministic_chunk_id(
                    document_id, new_version, draft.chunk_index, draft.text_hash
                )
                chunk_rows.append(
                    (
                        cid,
                        document_id,
                        new_version,
                        0,
                        draft.chunk_index,
                        draft.text,
                        draft.normalized_text,
                        draft.text_hash,
                        draft.token_count,
                        draft.char_count,
                        json.dumps(draft.location.to_dict(), ensure_ascii=False),
                        json.dumps(draft.metadata, ensure_ascii=False),
                        now,
                    )
                )
                fts_rows.append((cid, document_id, filename, draft.normalized_text))

            if chunk_rows:
                conn.executemany(
                    """
                    INSERT INTO chunks (
                        chunk_id, document_id, version, is_active, chunk_index,
                        text, normalized_text, text_hash, token_count, char_count,
                        location_json, metadata_json, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    chunk_rows,
                )

            # 3. Swap FTS5 entries atomically.
            conn.execute("DELETE FROM chunks_fts WHERE document_id = ?", (document_id,))
            if fts_rows:
                conn.executemany(
                    "INSERT INTO chunks_fts (chunk_id, document_id, filename, normalized_text) VALUES (?, ?, ?, ?)",
                    fts_rows,
                )

            # 4. Promote new version active & drop old versions.
            conn.execute(
                "UPDATE chunks SET is_active = 1 WHERE document_id = ? AND version = ?",
                (document_id, new_version),
            )
            conn.execute(
                "DELETE FROM chunks WHERE document_id = ? AND version != ?",
                (document_id, new_version),
            )

            # 5. Update document state.
            conn.execute(
                """
                UPDATE documents
                SET content_hash = ?,
                    file_size = ?,
                    mtime_ns = ?,
                    title = ?,
                    page_count = ?,
                    status = ?,
                    active_version = ?,
                    chunk_count = ?,
                    parser_name = ?,
                    embedding_profile = ?,
                    error_code = NULL,
                    error_message = NULL,
                    deleted_at = NULL,
                    last_seen_at = ?,
                    indexed_at = ?,
                    updated_at = ?
                WHERE document_id = ?
                """,
                (
                    content_hash,
                    file_size,
                    mtime_ns,
                    title,
                    page_count,
                    str(status),
                    new_version,
                    len(chunk_rows),
                    parser_name,
                    embedding_profile,
                    now,
                    now,
                    now,
                    document_id,
                ),
            )
        return len(chunk_rows)

    def list_failed(self, *, limit: int = 100, offset: int = 0) -> dict[str, Any]:
        with self._db.read() as conn:
            total_row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM documents WHERE status = 'failed' AND deleted_at IS NULL"
            ).fetchone()
            rows = conn.execute(
                """
                SELECT * FROM documents
                WHERE status = 'failed' AND deleted_at IS NULL
                ORDER BY updated_at DESC
                LIMIT ? OFFSET ?
                """,
                (limit, offset),
            ).fetchall()
            return {
                "total": int(total_row["cnt"]) if total_row else 0,
                "items": [_row_to_document(r).to_dict() for r in rows],
            }

    def get_preview(
        self, document_id: str, *, chunk_id: str | None = None, window: int = 6
    ) -> dict[str, Any] | None:
        doc = self.get_by_id(document_id)
        if doc is None:
            return None
        with self._db.read() as conn:
            start_idx = 0
            if chunk_id:
                hit = conn.execute(
                    "SELECT chunk_index FROM chunks WHERE chunk_id = ? AND document_id = ? AND is_active = 1",
                    (chunk_id, document_id),
                ).fetchone()
                if hit:
                    start_idx = max(0, int(hit["chunk_index"]) - window // 2)
            rows = conn.execute(
                """
                SELECT chunk_id, chunk_index, text, token_count, char_count, location_json, metadata_json
                FROM chunks
                WHERE document_id = ? AND is_active = 1 AND chunk_index >= ?
                ORDER BY chunk_index ASC
                LIMIT ?
                """,
                (document_id, start_idx, window),
            ).fetchall()
            chunks = [
                {
                    "chunk_id": str(r["chunk_id"]),
                    "chunk_index": int(r["chunk_index"]),
                    "text": str(r["text"]),
                    "token_count": int(r["token_count"]),
                    "char_count": int(r["char_count"]),
                    "location": json.loads(r["location_json"]),
                    "metadata": json.loads(r["metadata_json"]),
                }
                for r in rows
            ]
        return {"document": doc.to_dict(), "chunks": chunks}

    def set_embedding_profile(self, document_id: str, embedding_profile: str | None) -> None:
        now = utc_now_iso()
        with self._db.transaction() as conn:
            conn.execute(
                "UPDATE documents SET embedding_profile = ?, updated_at = ? WHERE document_id = ?",
                (embedding_profile, now, document_id),
            )

    def list_indexed_documents(self) -> list[DocumentRecord]:
        with self._db.read() as conn:
            rows = conn.execute(
                """
                SELECT * FROM documents
                WHERE status = 'indexed' AND deleted_at IS NULL
                ORDER BY updated_at ASC
                """
            ).fetchall()
            return [_row_to_document(r) for r in rows]

    def list_active_chunks_for_document(self, document_id: str) -> list[dict[str, Any]]:
        with self._db.read() as conn:
            rows = conn.execute(
                """
                SELECT chunk_id, chunk_index, text, version
                FROM chunks
                WHERE document_id = ? AND is_active = 1
                ORDER BY chunk_index ASC
                """,
                (document_id,),
            ).fetchall()
            return [dict(r) for r in rows]

    def list_documents(
        self,
        *,
        folder_id: str | None = None,
        status: str | None = None,
        search: str | None = None,
        limit: int = 200,
        offset: int = 0,
    ) -> dict[str, Any]:
        where: list[str] = []
        params: list[Any] = []
        if folder_id:
            where.append("folder_id = ?")
            params.append(folder_id)
        if status and status != "all":
            where.append("status = ?")
            params.append(status)
        if search and search.strip():
            like = f"%{search.strip()}%"
            where.append("(filename LIKE ? OR path LIKE ?)")
            params.extend((like, like))
        where_sql = f"WHERE {' AND '.join(where)}" if where else ""
        with self._db.read() as conn:
            total_row = conn.execute(
                f"SELECT COUNT(*) AS cnt FROM documents {where_sql}",
                tuple(params),
            ).fetchone()
            rows = conn.execute(
                f"""
                SELECT * FROM documents
                {where_sql}
                ORDER BY updated_at DESC
                LIMIT ? OFFSET ?
                """,
                tuple([*params, max(1, min(limit, 500)), max(0, offset)]),
            ).fetchall()
            return {
                "total": int(total_row["cnt"]) if total_row else 0,
                "items": [_row_to_document(r).to_dict() for r in rows],
            }

    def list_user_excluded(self) -> list[DocumentRecord]:
        with self._db.read() as conn:
            rows = conn.execute(
                """
                SELECT * FROM documents
                WHERE status = 'excluded' AND error_code = 'USER_EXCLUDED' AND deleted_at IS NULL
                ORDER BY updated_at DESC
                """
            ).fetchall()
            return [_row_to_document(r) for r in rows]

    def get_aggregate_stats(self) -> dict[str, Any]:
        with self._db.read() as conn:
            row = conn.execute(
                """
                SELECT
                    (SELECT COUNT(*) FROM tracked_folders) AS tracked_folders,
                    COUNT(CASE WHEN status = 'indexed' AND deleted_at IS NULL THEN 1 END) AS indexed_documents,
                    COUNT(CASE WHEN status = 'empty_text' AND deleted_at IS NULL THEN 1 END) AS empty_text_documents,
                    COUNT(CASE WHEN status = 'indexed' AND deleted_at IS NULL AND embedding_profile IS NOT NULL THEN 1 END) AS embedded_documents,
                    COALESCE(SUM(CASE WHEN status = 'indexed' AND deleted_at IS NULL THEN chunk_count ELSE 0 END), 0) AS total_chunks,
                    COUNT(CASE WHEN status = 'failed' AND deleted_at IS NULL THEN 1 END) AS failed_documents,
                    COUNT(CASE WHEN status IN ('pending','modified','indexing') AND deleted_at IS NULL THEN 1 END) AS pending_changes,
                    MAX(CASE WHEN status IN ('indexed','empty_text') AND deleted_at IS NULL THEN indexed_at END) AS last_sync_at
                FROM documents
                """
            ).fetchone()
            return {
                "tracked_folders": int(row["tracked_folders"]) if row else 0,
                "indexed_documents": int(row["indexed_documents"]) if row else 0,
                "empty_text_documents": int(row["empty_text_documents"]) if row else 0,
                "embedded_documents": int(row["embedded_documents"]) if row else 0,
                "total_chunks": int(row["total_chunks"]) if row else 0,
                "failed_documents": int(row["failed_documents"]) if row else 0,
                "pending_changes": int(row["pending_changes"]) if row else 0,
                "last_sync_at": row["last_sync_at"] if row else None,
            }


class SettingsRepository:
    """Simple key/value JSON store backed by app_settings."""

    def __init__(self, db: SqliteDatabase) -> None:
        self._db = db

    def get(self, key: str, default: Any = None) -> Any:
        with self._db.read() as conn:
            row = conn.execute(
                "SELECT value_json FROM app_settings WHERE key = ?", (key,)
            ).fetchone()
            if row is None:
                return default
            return json.loads(row["value_json"])

    def set(self, key: str, value: Any) -> None:
        now = utc_now_iso()
        with self._db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO app_settings (key, value_json, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET
                    value_json = excluded.value_json,
                    updated_at = excluded.updated_at
                """,
                (key, json.dumps(value, ensure_ascii=False), now),
            )

    def delete(self, key: str) -> None:
        with self._db.transaction() as conn:
            conn.execute("DELETE FROM app_settings WHERE key = ?", (key,))


class JobRepository:
    def __init__(self, db: SqliteDatabase) -> None:
        self._db = db

    def create_job(
        self,
        *,
        job_type: str,
        folder_id: str | None = None,
        total_items: int = 0,
        options: dict[str, Any] | None = None,
    ) -> str:
        job_id = str(uuid.uuid4())
        now = utc_now_iso()
        with self._db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO indexing_jobs (
                    job_id, job_type, folder_id, status, total_items,
                    options_json, started_at, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    job_id,
                    str(job_type),
                    folder_id,
                    str(JobStatus.RUNNING),
                    total_items,
                    json.dumps(options or {}),
                    now,
                    now,
                    now,
                ),
            )
        return job_id

    def update_job_counts(
        self,
        job_id: str,
        *,
        status: str | None = None,
        total_items: int | None = None,
        processed_items: int | None = None,
        succeeded_items: int | None = None,
        failed_items: int | None = None,
        skipped_items: int | None = None,
        error_message: str | None = None,
        finished: bool = False,
    ) -> None:
        now = utc_now_iso()
        sets: list[str] = ["updated_at = ?"]
        vals: list[Any] = [now]
        for col, val in (
            ("status", str(status) if status is not None else None),
            ("total_items", total_items),
            ("processed_items", processed_items),
            ("succeeded_items", succeeded_items),
            ("failed_items", failed_items),
            ("skipped_items", skipped_items),
            ("error_message", error_message),
        ):
            if val is not None:
                sets.append(f"{col} = ?")
                vals.append(val)
        if finished:
            sets.append("finished_at = ?")
            vals.append(now)
        vals.append(job_id)
        with self._db.transaction() as conn:
            conn.execute(
                f"UPDATE indexing_jobs SET {', '.join(sets)} WHERE job_id = ?",
                tuple(vals),
            )

    def record_job_item(
        self,
        *,
        job_id: str,
        document_id: str,
        action: str,
        status: str,
        attempts: int = 1,
        error_code: str | None = None,
        error_message: str | None = None,
        duration_ms: int | None = None,
    ) -> None:
        now = utc_now_iso()
        with self._db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO indexing_job_items (
                    job_id, document_id, action, status, attempts,
                    error_code, error_message, duration_ms, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(job_id, document_id) DO UPDATE SET
                    status = excluded.status,
                    attempts = excluded.attempts,
                    error_code = excluded.error_code,
                    error_message = excluded.error_message,
                    duration_ms = excluded.duration_ms,
                    updated_at = excluded.updated_at
                """,
                (
                    job_id,
                    document_id,
                    action,
                    status,
                    attempts,
                    error_code,
                    error_message,
                    duration_ms,
                    now,
                ),
            )

    def get_latest_job(self) -> dict[str, Any] | None:
        with self._db.read() as conn:
            row = conn.execute(
                "SELECT * FROM indexing_jobs ORDER BY created_at DESC LIMIT 1"
            ).fetchone()
            return dict(row) if row else None

    def recover_after_crash(self) -> dict[str, int]:
        """Clean up uncommitted chunks and mark interrupted jobs on startup."""
        now = utc_now_iso()
        with self._db.transaction() as conn:
            jobs_cur = conn.execute(
                """
                UPDATE indexing_jobs
                SET status = ?, finished_at = ?, updated_at = ?,
                    error_message = COALESCE(error_message, 'Interrupted by previous shutdown.')
                WHERE status IN ('running', 'paused', 'queued')
                """,
                (str(JobStatus.INTERRUPTED), now, now),
            )
            chunks_cur = conn.execute("DELETE FROM chunks WHERE is_active = 0")
            docs_cur = conn.execute(
                "UPDATE documents SET status = ?, updated_at = ? WHERE status = ?",
                (str(DocumentStatus.PENDING), now, str(DocumentStatus.INDEXING)),
            )
            return {
                "interrupted_jobs": jobs_cur.rowcount,
                "removed_staged_chunks": chunks_cur.rowcount,
                "reset_documents": docs_cur.rowcount,
            }


class EventRepository:
    def __init__(self, db: SqliteDatabase) -> None:
        self._db = db

    def record(
        self,
        *,
        event_type: str,
        path: str,
        document_id: str | None = None,
        folder_id: str | None = None,
        old_path: str | None = None,
        dedup_key: str | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        now = utc_now_iso()
        key = dedup_key or f"{event_type}:{path.lower()}:{now}"
        with self._db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO document_events (
                    document_id, folder_id, event_type, path, old_path,
                    dedup_key, details_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    document_id,
                    folder_id,
                    event_type,
                    path,
                    old_path,
                    key,
                    json.dumps(details or {}, ensure_ascii=False),
                    now,
                ),
            )

    def has_unacked_dedup_key(self, dedup_key: str) -> bool:
        with self._db.read() as conn:
            row = conn.execute(
                """
                SELECT 1 FROM document_events
                WHERE dedup_key = ? AND is_acknowledged = 0
                LIMIT 1
                """,
                (dedup_key,),
            ).fetchone()
            return row is not None

    def has_dedup_key(self, dedup_key: str) -> bool:
        """Return True if dedup_key was already recorded (pending or dismissed)."""
        with self._db.read() as conn:
            row = conn.execute(
                "SELECT 1 FROM document_events WHERE dedup_key = ? LIMIT 1",
                (dedup_key,),
            ).fetchone()
            return row is not None

    def list_unacked_events_by_type(self, event_type: str) -> list[dict[str, Any]]:
        with self._db.read() as conn:
            rows = conn.execute(
                """
                SELECT event_id, document_id, folder_id, path
                FROM document_events
                WHERE is_acknowledged = 0 AND event_type = ?
                ORDER BY event_id DESC
                """,
                (event_type,),
            ).fetchall()
            return [dict(r) for r in rows]

    def list_pending_changes(self, *, limit: int = 50) -> dict[str, Any]:
        with self._db.read() as conn:
            total_row = conn.execute(
                """
                SELECT COUNT(*) AS cnt FROM document_events
                WHERE is_acknowledged = 0
                  AND event_type IN ('created', 'modified', 'renamed', 'deleted')
                """
            ).fetchone()
            rows = conn.execute(
                """
                SELECT event_id, document_id, folder_id, event_type, path, old_path,
                       dedup_key, details_json, created_at
                FROM document_events
                WHERE is_acknowledged = 0
                  AND event_type IN ('created', 'modified', 'renamed', 'deleted')
                ORDER BY event_id DESC
                LIMIT ?
                """,
                (max(1, min(limit, 200)),),
            ).fetchall()
            return {
                "total": int(total_row["cnt"]) if total_row else 0,
                "items": [
                    {
                        "event_id": int(r["event_id"]),
                        "document_id": r["document_id"],
                        "folder_id": r["folder_id"],
                        "event_type": str(r["event_type"]),
                        "path": str(r["path"]),
                        "old_path": r["old_path"],
                        "details": json.loads(r["details_json"]),
                        "created_at": str(r["created_at"]),
                    }
                    for r in rows
                ],
            }

    def acknowledge_pending_changes(self) -> int:
        with self._db.transaction() as conn:
            cur = conn.execute(
                """
                UPDATE document_events
                SET is_acknowledged = 1, is_notified = 1
                WHERE is_acknowledged = 0
                  AND event_type IN ('created', 'modified', 'renamed', 'deleted')
                """
            )
            return cur.rowcount

    def list_recent(self, *, limit: int = 30, offset: int = 0) -> list[dict[str, Any]]:
        with self._db.read() as conn:
            rows = conn.execute(
                """
                SELECT event_id, document_id, folder_id, event_type, path, old_path,
                       details_json, created_at
                FROM document_events
                ORDER BY event_id DESC
                LIMIT ? OFFSET ?
                """,
                (limit, offset),
            ).fetchall()
            return [
                {
                    "event_id": int(r["event_id"]),
                    "document_id": r["document_id"],
                    "folder_id": r["folder_id"],
                    "event_type": str(r["event_type"]),
                    "path": str(r["path"]),
                    "old_path": r["old_path"],
                    "details": json.loads(r["details_json"]),
                    "created_at": str(r["created_at"]),
                }
                for r in rows
            ]


def _normalize_extensions(exts: list[str]) -> list[str]:
    cleaned: list[str] = []
    seen: set[str] = set()
    for raw in exts:
        val = raw.strip().lower()
        if not val:
            continue
        if not val.startswith("."):
            val = "." + val
        if val not in seen:
            seen.add(val)
            cleaned.append(val)
    return cleaned
