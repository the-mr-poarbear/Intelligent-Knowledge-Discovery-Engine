"""Consumes debounced Watchdog events, updates SQLite state, and deduplicates notifications."""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any

from lkde.domain.models import DocumentStatus
from lkde.infrastructure.fs.discovery import compute_sha256
from lkde.infrastructure.storage.sqlite.repositories import (
    DocumentRepository,
    EventRepository,
    normalize_path_and_key,
)
from lkde.infrastructure.watcher.monitor import FsChangeEvent

logger = logging.getLogger("lkde.change_monitor")
Notifier = Callable[[str, dict[str, Any]], None]


class ChangeMonitorService:
    """Applies live filesystem changes to SQLite without spamming duplicate notifications."""

    def __init__(
        self,
        *,
        documents: DocumentRepository,
        events: EventRepository,
        notifier: Notifier,
        vector_cleanup: Callable[[str], None] | None = None,
    ) -> None:
        self._documents = documents
        self._events = events
        self._notifier = notifier
        self._vector_cleanup = vector_cleanup or (lambda _doc_id: None)

    def handle_batch(self, batch: list[FsChangeEvent]) -> dict[str, int]:
        """Process a coalesced batch of FS events; returns summary counts."""
        counts = {"created": 0, "modified": 0, "renamed": 0, "deleted": 0}
        emitted_items: list[dict[str, Any]] = []

        for evt in batch:
            norm_path, path_key = normalize_path_and_key(evt.path)
            if evt.event_type == "created":
                recorded = self._handle_created(evt.folder_id, norm_path, path_key)
            elif evt.event_type == "modified":
                recorded = self._handle_modified(evt.folder_id, norm_path, path_key)
            elif evt.event_type == "renamed":
                recorded = self._handle_renamed(evt.folder_id, norm_path, path_key, evt.old_path)
            elif evt.event_type == "deleted":
                recorded = self._handle_deleted(evt.folder_id, norm_path, path_key)
            else:
                recorded = None

            if recorded is not None:
                counts[evt.event_type] = counts.get(evt.event_type, 0) + 1
                emitted_items.append(recorded)

        if emitted_items:
            pending = self._events.list_pending_changes(limit=50)
            logger.info(
                "Watchdog batch emitted pending changes",
                extra={"summary": counts, "pending_total": pending["total"]},
            )
            self._notifier(
                "watcher.changes_detected",
                {
                    "source": "watchdog",
                    "counts": counts,
                    "pending_total": pending["total"],
                    "recent": emitted_items[:10],
                },
            )
        return counts

    def _record_if_new(
        self,
        *,
        event_type: str,
        path: str,
        dedup_key: str,
        document_id: str | None = None,
        folder_id: str | None = None,
        old_path: str | None = None,
    ) -> dict[str, Any] | None:
        if self._events.has_unacked_dedup_key(dedup_key):
            return None
        self._events.record(
            event_type=event_type,
            document_id=document_id,
            folder_id=folder_id,
            path=path,
            old_path=old_path,
            dedup_key=dedup_key,
        )
        return {
            "event_type": event_type,
            "path": path,
            "old_path": old_path,
            "document_id": document_id,
        }

    def _handle_created(self, folder_id: str, path: str, path_key: str) -> dict[str, Any] | None:
        p = Path(path)
        if not p.is_file():
            return None
        existing = self._documents.get_by_path_key(path_key)
        if existing is not None and existing.deleted_at is None:
            if existing.status == str(DocumentStatus.EXCLUDED) and existing.error_code == "USER_EXCLUDED":
                return None
            return None
        try:
            st = p.stat()
            file_hash = compute_sha256(p)
        except OSError:
            return None
        dedup_key = f"created:{path_key}:{file_hash[:16]}"
        doc_id = existing.document_id if existing else None
        return self._record_if_new(
            event_type="created",
            path=path,
            dedup_key=dedup_key,
            document_id=doc_id,
            folder_id=folder_id,
        )

    def _handle_modified(self, folder_id: str, path: str, path_key: str) -> dict[str, Any] | None:
        p = Path(path)
        if not p.is_file():
            return None
        existing = self._documents.get_by_path_key(path_key)
        if existing is None or existing.deleted_at is not None:
            return self._handle_created(folder_id, path, path_key)
        if existing.status == str(DocumentStatus.EXCLUDED) and existing.error_code == "USER_EXCLUDED":
            return None
        try:
            st = p.stat()
            file_hash = compute_sha256(p)
        except OSError:
            return None
        # Ignore timestamp-only touches (and unchanged failed files) where content hash is identical!
        if existing.content_hash == file_hash:
            if existing.status != str(DocumentStatus.FAILED):
                self._documents.touch_seen(
                    existing.document_id,
                    file_size=int(st.st_size),
                    mtime_ns=int(st.st_mtime_ns),
                    os_file_id=existing.os_file_id,
                )
            return None
        self._documents.mark_status(existing.document_id, str(DocumentStatus.MODIFIED))
        dedup_key = f"modified:{path_key}:{file_hash[:16]}"
        return self._record_if_new(
            event_type="modified",
            path=path,
            dedup_key=dedup_key,
            document_id=existing.document_id,
            folder_id=folder_id,
        )

    def _handle_renamed(
        self, folder_id: str, path: str, path_key: str, old_path: str | None
    ) -> dict[str, Any] | None:
        p = Path(path)
        if not p.is_file() or not old_path:
            return self._handle_created(folder_id, path, path_key)
        _, old_key = normalize_path_and_key(old_path)
        old_doc = self._documents.get_by_path_key(old_key)
        if old_doc is None or old_doc.deleted_at is not None:
            return self._handle_created(folder_id, path, path_key)
        try:
            st = p.stat()
        except OSError:
            return None
        self._documents.apply_rename(
            old_doc.document_id,
            new_path=path,
            new_path_key=path_key,
            file_size=int(st.st_size),
            mtime_ns=int(st.st_mtime_ns),
            os_file_id=old_doc.os_file_id,
        )
        dedup_key = f"renamed:{path_key}:{old_doc.content_hash[:12] if old_doc.content_hash else 'x'}"
        return self._record_if_new(
            event_type="renamed",
            path=path,
            old_path=old_path,
            dedup_key=dedup_key,
            document_id=old_doc.document_id,
            folder_id=folder_id,
        )

    def _handle_deleted(self, folder_id: str, path: str, path_key: str) -> dict[str, Any] | None:
        existing = self._documents.get_by_path_key(path_key)
        if existing is None or existing.deleted_at is not None:
            return None
        self._documents.mark_status(
            existing.document_id,
            str(DocumentStatus.DELETED),
            deleted=True,
            clear_chunks=True,
        )
        self._vector_cleanup(existing.document_id)
        dedup_key = f"deleted:{path_key}"
        return self._record_if_new(
            event_type="deleted",
            path=path,
            dedup_key=dedup_key,
            document_id=existing.document_id,
            folder_id=folder_id,
        )
