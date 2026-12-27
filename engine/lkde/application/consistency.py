"""Lightweight startup consistency checker + deep SQLite/Qdrant orphan verifier."""

from __future__ import annotations

import logging
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

from lkde.domain.models import DocumentRecord, DocumentStatus, TrackedFolder
from lkde.infrastructure.fs.discovery import compute_sha256, discover_folder_files
from lkde.infrastructure.storage.qdrant.store import QdrantLocalVectorStore
from lkde.infrastructure.storage.sqlite.connection import SqliteDatabase
from lkde.infrastructure.storage.sqlite.repositories import (
    DocumentRepository,
    EventRepository,
    FolderRepository,
)

logger = logging.getLogger("lkde.consistency")
Notifier = Callable[[str, dict[str, Any]], None]


class ConsistencyChecker:
    """
    Detects offline filesystem changes on launch WITHOUT re-parsing files.

    Also verifies & optionally repairs drift between SQLite (source of truth) and Qdrant.
    """

    def __init__(
        self,
        *,
        db: SqliteDatabase,
        folders: FolderRepository,
        documents: DocumentRepository,
        events: EventRepository,
        vectors: QdrantLocalVectorStore,
        notifier: Notifier,
    ) -> None:
        self._db = db
        self._folders = folders
        self._documents = documents
        self._events = events
        self._vectors = vectors
        self._notifier = notifier

    def run_startup_check(self, *, active_collection: str | None = None) -> dict[str, Any]:
        """Fast metadata-first scan detecting offline created/modified/renamed/deleted files."""
        summary = {"created": 0, "modified": 0, "renamed": 0, "deleted": 0, "unchanged": 0}
        enabled_folders = [
            f
            for item in self._folders.list_folders()
            if item["is_enabled"] and (f := self._folders.get_folder(item["folder_id"])) is not None
        ]

        for folder in enabled_folders:
            if not Path(folder.path).is_dir():
                continue
            try:
                discovered = discover_folder_files(folder)
            except OSError:
                continue
            self._check_folder(folder, discovered, summary, active_collection=active_collection)

        total_changes = summary["created"] + summary["modified"] + summary["renamed"] + summary["deleted"]
        pending = self._events.list_pending_changes(limit=50)
        if total_changes > 0:
            self._notifier(
                "watcher.changes_detected",
                {
                    "source": "startup_check",
                    "counts": {k: summary[k] for k in ("created", "modified", "renamed", "deleted")},
                    "pending_total": pending["total"],
                    "recent": pending["items"][:10],
                },
            )
        logger.info("Startup consistency check complete", extra={"summary": summary})
        return {**summary, "pending_total": pending["total"]}

    def _check_folder(
        self,
        folder: TrackedFolder,
        discovered: list[Any],
        summary: dict[str, int],
        *,
        active_collection: str | None,
    ) -> None:
        existing_docs = self._documents.list_by_folder(folder.folder_id)
        by_path_key = {d.path_key: d for d in existing_docs}
        discovered_keys = {f.path_key for f in discovered}

        missing_docs: list[DocumentRecord] = [
            d
            for d in existing_docs
            if d.path_key not in discovered_keys
            and d.deleted_at is None
            and d.status != str(DocumentStatus.EXCLUDED)
        ]
        missing_by_hash: dict[str, list[DocumentRecord]] = {}
        for doc in missing_docs:
            if doc.content_hash:
                missing_by_hash.setdefault(doc.content_hash, []).append(doc)
        matched_missing: set[str] = set()

        for item in discovered:
            existing = by_path_key.get(item.path_key)
            if existing is not None and existing.deleted_at is None:
                if existing.status == str(DocumentStatus.EXCLUDED) and existing.error_code == "USER_EXCLUDED":
                    summary["unchanged"] += 1
                    continue
                if (
                    existing.file_size == item.file_size
                    and existing.mtime_ns == item.mtime_ns
                    and existing.status in (str(DocumentStatus.INDEXED), str(DocumentStatus.EMPTY_TEXT))
                ):
                    summary["unchanged"] += 1
                    continue
                try:
                    file_hash = compute_sha256(Path(item.path))
                except OSError:
                    continue
                if (
                    existing.content_hash == file_hash
                    and existing.status
                    in (
                        str(DocumentStatus.INDEXED),
                        str(DocumentStatus.EMPTY_TEXT),
                        str(DocumentStatus.FAILED),
                    )
                ):
                    # Unchanged content (including already-quarantined failed docs): do not
                    # wipe error_code or emit a fake "modified" alert.
                    if existing.status != str(DocumentStatus.FAILED):
                        self._documents.touch_seen(
                            existing.document_id,
                            file_size=item.file_size,
                            mtime_ns=item.mtime_ns,
                            os_file_id=item.os_file_id,
                        )
                    summary["unchanged"] += 1
                    continue
                dedup = f"modified:{item.path_key}:{file_hash[:16]}"
                if self._events.has_dedup_key(dedup):
                    # Exact content hash was already alerted/dismissed -> stay quiet on refresh.
                    summary["unchanged"] += 1
                    continue
                if existing.status != str(DocumentStatus.MODIFIED):
                    self._documents.mark_status(existing.document_id, str(DocumentStatus.MODIFIED))
                self._events.record(
                    event_type="modified",
                    document_id=existing.document_id,
                    folder_id=folder.folder_id,
                    path=item.path,
                    dedup_key=dedup,
                )
                summary["modified"] += 1
                continue

            # New or renamed path
            try:
                file_hash = compute_sha256(Path(item.path))
            except OSError:
                continue
            candidates = [
                c for c in missing_by_hash.get(file_hash, []) if c.document_id not in matched_missing
            ]
            if candidates:
                candidates.sort(
                    key=lambda c: 0 if (item.os_file_id and c.os_file_id == item.os_file_id) else 1
                )
                doc = candidates[0]
                matched_missing.add(doc.document_id)
                old_path = doc.path
                self._documents.apply_rename(
                    doc.document_id,
                    new_path=item.path,
                    new_path_key=item.path_key,
                    file_size=item.file_size,
                    mtime_ns=item.mtime_ns,
                    os_file_id=item.os_file_id,
                )
                dedup = f"renamed:{item.path_key}:{file_hash[:12]}"
                if not self._events.has_unacked_dedup_key(dedup):
                    self._events.record(
                        event_type="renamed",
                        document_id=doc.document_id,
                        folder_id=folder.folder_id,
                        path=item.path,
                        old_path=old_path,
                        dedup_key=dedup,
                    )
                summary["renamed"] += 1
                continue

            dedup = f"created:{item.path_key}:{file_hash[:16]}"
            if self._events.has_dedup_key(dedup):
                summary["unchanged"] += 1
                continue
            self._events.record(
                event_type="created",
                folder_id=folder.folder_id,
                path=item.path,
                dedup_key=dedup,
            )
            summary["created"] += 1

        for doc in missing_docs:
            if doc.document_id in matched_missing:
                continue
            if os.path.isfile(doc.path):
                self._documents.mark_status(
                    doc.document_id, str(DocumentStatus.EXCLUDED), clear_chunks=True
                )
            else:
                self._documents.mark_status(
                    doc.document_id, str(DocumentStatus.DELETED), deleted=True, clear_chunks=True
                )
                dedup = f"deleted:{doc.path_key}"
                if not self._events.has_unacked_dedup_key(dedup):
                    self._events.record(
                        event_type="deleted",
                        document_id=doc.document_id,
                        folder_id=folder.folder_id,
                        path=doc.path,
                        dedup_key=dedup,
                    )
                summary["deleted"] += 1
            if active_collection:
                self._vectors.delete_document(active_collection, doc.document_id)

    def verify_storage(
        self, *, collection: str, repair: bool = False
    ) -> dict[str, Any]:
        """Verify SQLite (source of truth) vs Qdrant vectors and optionally sweep orphans."""
        with self._db.read() as conn:
            active_docs = {
                str(r["document_id"]): int(r["active_version"])
                for r in conn.execute(
                    """
                    SELECT document_id, active_version
                    FROM documents
                    WHERE deleted_at IS NULL AND status = 'indexed'
                    """
                ).fetchall()
            }
            uncommitted_chunks = int(
                conn.execute("SELECT COUNT(*) FROM chunks WHERE is_active = 0").fetchone()[0]
            )
            missing_embeddings = int(
                conn.execute(
                    """
                    SELECT COUNT(*) FROM documents
                    WHERE deleted_at IS NULL AND status = 'indexed' AND embedding_profile IS NULL
                    """
                ).fetchone()[0]
            )

        qdrant_points = self._vectors.list_point_doc_versions(collection)
        orphan_point_ids = [
            pid
            for pid, doc_id, ver in qdrant_points
            if active_docs.get(doc_id) != ver
        ]

        repaired_vectors = 0
        repaired_chunks = 0
        if repair:
            if orphan_point_ids:
                self._vectors.delete_point_ids(collection, orphan_point_ids)
                repaired_vectors = len(orphan_point_ids)
            if uncommitted_chunks > 0:
                with self._db.transaction() as conn:
                    cur = conn.execute("DELETE FROM chunks WHERE is_active = 0")
                    repaired_chunks = cur.rowcount

        return {
            "collection": collection,
            "active_documents": len(active_docs),
            "qdrant_vectors": len(qdrant_points),
            "orphan_vectors": len(orphan_point_ids),
            "uncommitted_chunks": uncommitted_chunks,
            "missing_embeddings": missing_embeddings,
            "healthy": len(orphan_point_ids) == 0 and uncommitted_chunks == 0,
            "repaired": repair,
            "repaired_vectors": repaired_vectors,
            "repaired_chunks": repaired_chunks,
        }
