"""Background indexing orchestrator with content hashing, renames, and job control."""

from __future__ import annotations

import logging
import os
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from lkde.domain.errors import EngineError, ErrorCode
from lkde.domain.models import (
    DocumentRecord,
    DocumentStatus,
    JobStatus,
    JobType,
    TrackedFolder,
)
from lkde.infrastructure.fs.discovery import (
    DiscoveredFile,
    compute_sha256,
    discover_folder_files,
)
from lkde.infrastructure.parsers.registry import ParserRegistry
from lkde.infrastructure.storage.qdrant.store import collection_name_for_profile
from lkde.infrastructure.storage.sqlite.repositories import (
    DocumentRepository,
    EventRepository,
    FolderRepository,
    JobRepository,
    deterministic_chunk_id,
)
from lkde.ports.chunker import Chunker
from lkde.ports.embedding import EmbeddingProvider
from lkde.ports.parser import DocumentParseError
from lkde.ports.vector_store import VectorPoint, VectorStore

logger = logging.getLogger("lkde.indexing")
Notifier = Callable[[str, dict[str, Any]], None]

_PROGRESS_INTERVAL_SEC = 0.25


@dataclass(slots=True)
class _WorkItem:
    folder: TrackedFolder
    document: DocumentRecord
    discovered: DiscoveredFile | None
    content_hash: str | None
    action: str  # 'index' | 'reindex' | 'retry'
    skip_encoding_check: bool = False


class IndexingOrchestrator:
    """Runs reliable, pausable, cancellable indexing jobs on a worker thread."""

    def __init__(
        self,
        *,
        folders: FolderRepository,
        documents: DocumentRepository,
        jobs: JobRepository,
        events: EventRepository,
        parser_registry: ParserRegistry,
        chunker: Chunker,
        notifier: Notifier,
        embedding_provider: EmbeddingProvider | None = None,
        vector_store: VectorStore | None = None,
        embedding_batch_size: int = 16,
    ) -> None:
        self._folders = folders
        self._documents = documents
        self._jobs = jobs
        self._events = events
        self._parsers = parser_registry
        self._chunker = chunker
        self._notifier = notifier
        self._embedder = embedding_provider
        self._vectors = vector_store
        self._embed_batch_size = max(1, embedding_batch_size)

        self._lock = threading.Lock()
        self._worker: threading.Thread | None = None
        self._active_job_id: str | None = None
        self._status: str = "idle"
        self._pause_event = threading.Event()
        self._pause_event.set()  # set == running (not paused)
        self._cancel_event = threading.Event()
        self._snapshot: dict[str, Any] = {
            "job_id": None,
            "job_type": None,
            "status": "idle",
            "processed": 0,
            "total": 0,
            "succeeded": 0,
            "failed": 0,
            "skipped": 0,
            "current_file": None,
            "current_stage": None,
            "docs_per_min": 0.0,
        }

    def is_running(self) -> bool:
        with self._lock:
            return self._worker is not None and self._worker.is_alive()

    def set_embedding_provider(self, provider: EmbeddingProvider) -> None:
        """Swap active embedding provider safely when no job is running."""
        with self._lock:
            if self._is_active_locked():
                raise EngineError(
                    ErrorCode.JOB_CONFLICT,
                    "Cannot switch embedding model while an indexing job is running.",
                )
            self._embedder = provider

    def get_status(self) -> dict[str, Any]:
        with self._lock:
            snap = dict(self._snapshot)
        if snap["job_id"] is None:
            latest = self._jobs.get_latest_job()
            if latest:
                snap["latest_job"] = latest
        return snap

    def start(
        self,
        *,
        job_type: str = JobType.INCREMENTAL,
        folder_id: str | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            if self._worker is not None and self._worker.is_alive():
                raise EngineError(
                    ErrorCode.JOB_CONFLICT,
                    "An indexing job is already running.",
                    {"job_id": self._active_job_id},
                )

            if folder_id is not None:
                folder = self._folders.get_folder(folder_id)
                if folder is None:
                    raise EngineError(ErrorCode.VALIDATION_ERROR, f"Unknown folder_id: {folder_id}")
                target_folders = [folder]
            else:
                target_folders = [
                    self._folders.get_folder(item["folder_id"])
                    for item in self._folders.list_folders()
                    if item["is_enabled"]
                ]
                target_folders = [f for f in target_folders if f is not None]

            job_id = self._jobs.create_job(
                job_type=job_type,
                folder_id=folder_id,
                options={"job_type": job_type},
            )
            self._active_job_id = job_id
            self._status = str(JobStatus.RUNNING)
            self._pause_event.set()
            self._cancel_event.clear()
            self._snapshot = {
                "job_id": job_id,
                "job_type": str(job_type),
                "status": str(JobStatus.RUNNING),
                "processed": 0,
                "total": 0,
                "succeeded": 0,
                "failed": 0,
                "skipped": 0,
                "current_file": None,
                "current_stage": "discovering",
                "docs_per_min": 0.0,
            }

            thread = threading.Thread(
                target=self._run_scan_job,
                args=(job_id, str(job_type), target_folders),
                name=f"lkde-index-{job_id[:8]}",
                daemon=True,
            )
            self._worker = thread
            thread.start()

        self._emit_state(job_id, str(JobStatus.RUNNING), "Indexing started.")
        return {"job_id": job_id, "status": str(JobStatus.RUNNING)}

    def retry_failed(self, document_ids: list[str] | None = None) -> dict[str, Any]:
        with self._lock:
            if self._worker is not None and self._worker.is_alive():
                raise EngineError(
                    ErrorCode.JOB_CONFLICT,
                    "An indexing job is already running.",
                    {"job_id": self._active_job_id},
                )

            if document_ids:
                docs = [
                    doc
                    for did in document_ids
                    if (doc := self._documents.get_by_id(did)) is not None and doc.deleted_at is None
                ]
            else:
                failed = self._documents.list_failed(limit=10000)
                docs = [
                    doc
                    for item in failed["items"]
                    if (doc := self._documents.get_by_id(item["document_id"])) is not None
                ]

            if not docs:
                return {"job_id": None, "status": "idle", "retried": 0}

            job_id = self._jobs.create_job(
                job_type=str(JobType.RETRY_FAILED),
                total_items=len(docs),
            )
            self._active_job_id = job_id
            self._status = str(JobStatus.RUNNING)
            self._pause_event.set()
            self._cancel_event.clear()
            self._snapshot = {
                "job_id": job_id,
                "job_type": str(JobType.RETRY_FAILED),
                "status": str(JobStatus.RUNNING),
                "processed": 0,
                "total": len(docs),
                "succeeded": 0,
                "failed": 0,
                "skipped": 0,
                "current_file": None,
                "current_stage": "retrying",
                "docs_per_min": 0.0,
            }

            thread = threading.Thread(
                target=self._run_retry_job,
                args=(job_id, docs),
                name=f"lkde-retry-{job_id[:8]}",
                daemon=True,
            )
            self._worker = thread
            thread.start()

        self._emit_state(job_id, str(JobStatus.RUNNING), f"Retrying {len(docs)} failed document(s).")
        return {"job_id": job_id, "status": str(JobStatus.RUNNING), "retried": len(docs)}

    def reindex_excluded(self) -> dict[str, Any]:
        """Re-index all manually excluded (USER_EXCLUDED) documents that still exist on disk."""
        with self._lock:
            if self._is_active_locked():
                raise EngineError(
                    ErrorCode.JOB_CONFLICT,
                    "An indexing job is already running.",
                    {"job_id": self._active_job_id},
                )
            docs = self._documents.list_user_excluded()
            if not docs:
                return {"job_id": None, "status": "idle", "queued": 0}

            work_items: list[_WorkItem] = []
            for doc in docs:
                folder = self._folders.get_folder(doc.folder_id)
                path = Path(doc.path)
                if folder is None or not path.is_file():
                    continue
                try:
                    st = path.stat()
                    disc = DiscoveredFile(
                        path=str(path.resolve()),
                        path_key=str(path.resolve()).lower(),
                        file_ext=path.suffix.lower(),
                        file_size=int(st.st_size),
                        mtime_ns=int(st.st_mtime_ns),
                        os_file_id=None,
                    )
                    file_hash = compute_sha256(path)
                except OSError:
                    continue
                work_items.append(
                    _WorkItem(
                        folder=folder,
                        document=doc,
                        discovered=disc,
                        content_hash=file_hash,
                        action="reindex",
                    )
                )

            if not work_items:
                return {"job_id": None, "status": "idle", "queued": 0}

            job_id = self._jobs.create_job(
                job_type=str(JobType.INCREMENTAL),
                total_items=len(work_items),
                options={"source": "reindex_excluded"},
            )
            self._active_job_id = job_id
            self._status = str(JobStatus.RUNNING)
            self._pause_event.set()
            self._cancel_event.clear()
            self._snapshot = {
                "job_id": job_id,
                "job_type": "reindex_excluded",
                "status": str(JobStatus.RUNNING),
                "processed": 0,
                "total": len(work_items),
                "succeeded": 0,
                "failed": 0,
                "skipped": 0,
                "current_file": None,
                "current_stage": "parsing",
                "docs_per_min": 0.0,
            }
            thread = threading.Thread(
                target=self._execute_work_items,
                args=(job_id, work_items, 0, time.monotonic()),
                name=f"lkde-excluded-{job_id[:8]}",
                daemon=True,
            )
            self._worker = thread
            thread.start()

        self._emit_state(job_id, str(JobStatus.RUNNING), f"Re-indexing {len(work_items)} excluded file(s).")
        return {"job_id": job_id, "status": str(JobStatus.RUNNING), "queued": len(work_items)}

    def rebuild_vector_index(self) -> dict[str, Any]:
        """Re-embed all active SQLite chunks into Qdrant without re-parsing files."""
        if self._embedder is None or self._vectors is None:
            raise EngineError(ErrorCode.STORAGE_ERROR, "Vector store or embedding provider is not configured.")
        if not self._embedder.is_available():
            raise EngineError(
                ErrorCode.MODEL_UNAVAILABLE,
                f"Embedding model '{self._embedder.model_id}' is not cached locally yet.",
            )

        with self._lock:
            if self._worker is not None and self._worker.is_alive():
                raise EngineError(
                    ErrorCode.JOB_CONFLICT,
                    "An indexing job is already running.",
                    {"job_id": self._active_job_id},
                )
            docs = self._documents.list_indexed_documents()
            job_id = self._jobs.create_job(
                job_type=str(JobType.REBUILD_VECTORS),
                total_items=len(docs),
            )
            self._active_job_id = job_id
            self._status = str(JobStatus.RUNNING)
            self._pause_event.set()
            self._cancel_event.clear()
            self._snapshot = {
                "job_id": job_id,
                "job_type": str(JobType.REBUILD_VECTORS),
                "status": str(JobStatus.RUNNING),
                "processed": 0,
                "total": len(docs),
                "succeeded": 0,
                "failed": 0,
                "skipped": 0,
                "current_file": None,
                "current_stage": "embedding",
                "docs_per_min": 0.0,
            }

            thread = threading.Thread(
                target=self._run_rebuild_vectors_job,
                args=(job_id, docs),
                name=f"lkde-rebuild-{job_id[:8]}",
                daemon=True,
            )
            self._worker = thread
            thread.start()

        self._emit_state(job_id, str(JobStatus.RUNNING), f"Rebuilding vector index for {len(docs)} document(s).")
        return {"job_id": job_id, "status": str(JobStatus.RUNNING), "total": len(docs)}

    def reindex_document(
        self, document_id: str, *, force_skip_encoding_check: bool = False
    ) -> dict[str, Any]:
        """Re-parse, re-chunk, and re-embed a single document (bypasses hash & USER_EXCLUDED)."""
        doc = self._documents.get_by_id(document_id)
        if doc is None:
            raise EngineError(ErrorCode.DOCUMENT_NOT_FOUND, f"Document not found: {document_id}")
        folder = self._folders.get_folder(doc.folder_id)
        if folder is None:
            raise EngineError(ErrorCode.VALIDATION_ERROR, "Parent tracked folder not found.")
        path = Path(doc.path)
        if not path.is_file():
            raise EngineError(ErrorCode.DOCUMENT_NOT_FOUND, f"File missing on disk: {doc.path}")

        with self._lock:
            if self._is_active_locked():
                raise EngineError(
                    ErrorCode.JOB_CONFLICT,
                    "An indexing job is already running.",
                    {"job_id": self._active_job_id},
                )
            st = path.stat()
            disc = DiscoveredFile(
                path=str(path.resolve()),
                path_key=str(path.resolve()).lower(),
                file_ext=path.suffix.lower(),
                file_size=int(st.st_size),
                mtime_ns=int(st.st_mtime_ns),
                os_file_id=None,
            )
            file_hash = compute_sha256(path)
            work_item = _WorkItem(
                folder=folder,
                document=doc,
                discovered=disc,
                content_hash=file_hash,
                action="force_reindex" if force_skip_encoding_check else "reindex",
                skip_encoding_check=force_skip_encoding_check,
            )
            job_id = self._jobs.create_job(
                job_type=str(JobType.INCREMENTAL),
                folder_id=folder.folder_id,
                total_items=1,
                options={"document_id": document_id, "force_skip_encoding_check": force_skip_encoding_check},
            )
            self._active_job_id = job_id
            self._status = str(JobStatus.RUNNING)
            self._pause_event.set()
            self._cancel_event.clear()
            self._snapshot = {
                "job_id": job_id,
                "job_type": "single_file",
                "status": str(JobStatus.RUNNING),
                "processed": 0,
                "total": 1,
                "succeeded": 0,
                "failed": 0,
                "skipped": 0,
                "current_file": disc.path,
                "current_stage": "parsing",
                "docs_per_min": 0.0,
            }
            thread = threading.Thread(
                target=self._execute_work_items,
                args=(job_id, [work_item], 0, time.monotonic()),
                name=f"lkde-single-{job_id[:8]}",
                daemon=True,
            )
            self._worker = thread
            thread.start()

        self._emit_state(job_id, str(JobStatus.RUNNING), f"Re-indexing {doc.filename}...")
        return {"job_id": job_id, "status": str(JobStatus.RUNNING), "document_id": document_id}

    def reembed_document(self, document_id: str) -> dict[str, Any]:
        """Re-embed a single document's active SQLite chunks into Qdrant without re-parsing."""
        if self._embedder is None or self._vectors is None:
            raise EngineError(ErrorCode.STORAGE_ERROR, "Vector store or embedding provider is not configured.")
        if not self._embedder.is_available():
            raise EngineError(
                ErrorCode.MODEL_UNAVAILABLE,
                f"Embedding model '{self._embedder.model_id}' is not cached locally yet.",
            )
        doc = self._documents.get_by_id(document_id)
        if doc is None or doc.deleted_at is not None:
            raise EngineError(ErrorCode.DOCUMENT_NOT_FOUND, f"Document not found: {document_id}")
        chunk_rows = self._documents.list_active_chunks_for_document(document_id)
        if not chunk_rows:
            raise EngineError(
                ErrorCode.VALIDATION_ERROR,
                "Document has no active chunks to embed. Try Re-index file instead.",
            )

        with self._lock:
            if self._is_active_locked():
                raise EngineError(
                    ErrorCode.JOB_CONFLICT,
                    "An indexing job is already running.",
                    {"job_id": self._active_job_id},
                )
            job_id = self._jobs.create_job(
                job_type=str(JobType.REBUILD_VECTORS),
                total_items=1,
                options={"document_id": document_id},
            )
            self._active_job_id = job_id
            self._status = str(JobStatus.RUNNING)
            self._pause_event.set()
            self._cancel_event.clear()
            self._snapshot = {
                "job_id": job_id,
                "job_type": "reembed_single",
                "status": str(JobStatus.RUNNING),
                "processed": 0,
                "total": 1,
                "succeeded": 0,
                "failed": 0,
                "skipped": 0,
                "current_file": doc.path,
                "current_stage": "embedding",
                "docs_per_min": 0.0,
            }
            thread = threading.Thread(
                target=self._run_rebuild_vectors_job,
                args=(job_id, [doc]),
                name=f"lkde-reembed-{job_id[:8]}",
                daemon=True,
            )
            self._worker = thread
            thread.start()

        self._emit_state(job_id, str(JobStatus.RUNNING), f"Re-embedding {doc.filename}...")
        return {"job_id": job_id, "status": str(JobStatus.RUNNING), "document_id": document_id}

    def unindex_document(self, document_id: str) -> dict[str, Any]:
        """Remove a document's chunks/FTS/vectors and mark USER_EXCLUDED so scans keep it ignored."""
        with self._lock:
            if self._is_active_locked():
                raise EngineError(
                    ErrorCode.JOB_CONFLICT,
                    "Cannot unindex a document while an indexing job is running.",
                )
        doc = self._documents.get_by_id(document_id)
        if doc is None:
            raise EngineError(ErrorCode.DOCUMENT_NOT_FOUND, f"Document not found: {document_id}")
        self._documents.mark_status(
            document_id,
            str(DocumentStatus.EXCLUDED),
            error_code="USER_EXCLUDED",
            error_message="Manually unindexed by user.",
            clear_chunks=True,
        )
        self._documents.set_embedding_profile(document_id, None)
        col = self._active_collection()
        if col and self._vectors is not None:
            self._vectors.delete_document(col, document_id)
        self._events.record(
            event_type="excluded",
            document_id=document_id,
            folder_id=doc.folder_id,
            path=doc.path,
            dedup_key=f"user_excluded:{doc.path_key}",
        )
        return {"unindexed": True, "document_id": document_id}

    def _active_collection(self) -> str | None:
        if self._embedder is None or self._vectors is None:
            return None
        return collection_name_for_profile(self._embedder.profile_id)

    def _run_rebuild_vectors_job(self, job_id: str, docs: list[DocumentRecord]) -> None:
        assert self._embedder is not None and self._vectors is not None
        started = time.monotonic()
        collection = collection_name_for_profile(self._embedder.profile_id)
        processed = 0
        succeeded = 0
        failed = 0
        last_emit = 0.0

        try:
            self._vectors.ensure_collection(collection, self._embedder.dimension)
            for doc in docs:
                if self._wait_if_paused():
                    self._finish_job(
                        job_id, JobStatus.CANCELLED, processed, succeeded, failed, 0, started
                    )
                    return

                self._update_snapshot(current_file=doc.path, current_stage="embedding")
                chunk_rows = self._documents.list_active_chunks_for_document(doc.document_id)
                if not chunk_rows:
                    processed += 1
                    continue

                try:
                    texts = [str(r["text"]) for r in chunk_rows]
                    vectors = self._embedder.embed_documents(
                        texts, batch_size=self._embed_batch_size
                    )
                    modified_ts = int(doc.mtime_ns // 1_000_000_000)
                    points = [
                        VectorPoint(
                            point_id=str(row["chunk_id"]),
                            vector=vec,
                            payload={
                                "document_id": doc.document_id,
                                "version": int(row["version"]),
                                "chunk_index": int(row["chunk_index"]),
                                "folder_id": doc.folder_id,
                                "file_ext": doc.file_ext,
                                "mtime_ns": doc.mtime_ns,
                                "modified_at_ts": modified_ts,
                            },
                        )
                        for row, vec in zip(chunk_rows, vectors, strict=True)
                    ]
                    self._vectors.upsert(collection, points)
                    self._documents.set_embedding_profile(doc.document_id, self._embedder.profile_id)
                    self._vectors.delete_document(
                        collection, doc.document_id, exclude_version=doc.active_version
                    )
                    succeeded += 1
                except Exception as exc:
                    logger.exception("Failed embedding document during rebuild", extra={"path": doc.path})
                    self._events.record(
                        event_type="failed",
                        document_id=doc.document_id,
                        folder_id=doc.folder_id,
                        path=doc.path,
                        details={"error_code": "EMBEDDING_ERROR", "message": str(exc)},
                    )
                    failed += 1

                processed += 1
                elapsed = max(0.001, time.monotonic() - started)
                self._update_snapshot(
                    processed=processed,
                    succeeded=succeeded,
                    failed=failed,
                    docs_per_min=round((processed / elapsed) * 60.0, 1),
                )
                self._jobs.update_job_counts(
                    job_id,
                    processed_items=processed,
                    succeeded_items=succeeded,
                    failed_items=failed,
                )
                now = time.monotonic()
                if now - last_emit >= _PROGRESS_INTERVAL_SEC or processed == len(docs):
                    self._emit_progress()
                    last_emit = now

            self._finish_job(
                job_id, JobStatus.COMPLETED, processed, succeeded, failed, 0, started
            )
        except Exception as exc:
            logger.exception("Vector rebuild job failed", extra={"job_id": job_id})
            self._jobs.update_job_counts(
                job_id, status=str(JobStatus.FAILED), error_message=str(exc), finished=True
            )
            self._update_snapshot(status=str(JobStatus.FAILED), current_stage="failed")
            self._emit_state(job_id, str(JobStatus.FAILED), str(exc))

    def pause(self) -> dict[str, Any]:
        with self._lock:
            if not self._is_active_locked():
                raise EngineError(ErrorCode.JOB_NOT_FOUND, "No active indexing job to pause.")
            job_id = self._active_job_id or ""
            self._pause_event.clear()
            self._status = str(JobStatus.PAUSED)
            self._snapshot["status"] = str(JobStatus.PAUSED)
            self._snapshot["current_stage"] = "paused"
        self._jobs.update_job_counts(job_id, status=str(JobStatus.PAUSED))
        self._emit_state(job_id, str(JobStatus.PAUSED), "Indexing paused.")
        return {"job_id": job_id, "status": str(JobStatus.PAUSED)}

    def resume(self) -> dict[str, Any]:
        with self._lock:
            if not self._is_active_locked():
                raise EngineError(ErrorCode.JOB_NOT_FOUND, "No active indexing job to resume.")
            job_id = self._active_job_id or ""
            self._pause_event.set()
            self._status = str(JobStatus.RUNNING)
            self._snapshot["status"] = str(JobStatus.RUNNING)
        self._jobs.update_job_counts(job_id, status=str(JobStatus.RUNNING))
        self._emit_state(job_id, str(JobStatus.RUNNING), "Indexing resumed.")
        return {"job_id": job_id, "status": str(JobStatus.RUNNING)}

    def cancel(self) -> dict[str, Any]:
        with self._lock:
            if not self._is_active_locked():
                raise EngineError(ErrorCode.JOB_NOT_FOUND, "No active indexing job to cancel.")
            job_id = self._active_job_id or ""
            self._cancel_event.set()
            # Unblock worker if it is currently paused.
            self._pause_event.set()
        self._emit_state(job_id, str(JobStatus.CANCELLED), "Cancelling indexing job...")
        return {"job_id": job_id, "status": "cancelling"}

    def wait_for_idle(self, timeout: float = 5.0) -> None:
        with self._lock:
            worker = self._worker
        if worker is not None and worker.is_alive():
            worker.join(timeout=timeout)

    def shutdown(self) -> None:
        with self._lock:
            if self._is_active_locked():
                self._cancel_event.set()
                self._pause_event.set()
        self.wait_for_idle(timeout=5.0)

    def _is_active_locked(self) -> bool:
        return self._worker is not None and self._worker.is_alive()

    def _wait_if_paused(self) -> bool:
        """Wait while paused; return True if cancelled."""
        while not self._pause_event.is_set():
            if self._cancel_event.is_set():
                return True
            self._pause_event.wait(timeout=0.1)
        return self._cancel_event.is_set()

    def _run_scan_job(
        self, job_id: str, job_type: str, folders: list[TrackedFolder]
    ) -> None:
        started = time.monotonic()
        work_items: list[_WorkItem] = []
        skipped = 0

        try:
            for folder in folders:
                if self._wait_if_paused():
                    self._finish_job(job_id, JobStatus.CANCELLED, 0, 0, 0, skipped, started)
                    return

                self._update_snapshot(current_stage="discovering", current_file=folder.path)
                self._emit_progress()

                try:
                    discovered = discover_folder_files(folder)
                except FileNotFoundError as exc:
                    logger.warning("Tracked folder unavailable", extra={"folder": folder.path})
                    self._events.record(
                        event_type="failed",
                        path=folder.path,
                        folder_id=folder.folder_id,
                        details={"error_code": "FOLDER_NOT_FOUND", "message": str(exc)},
                    )
                    continue

                items, folder_skipped = self._reconcile_folder(
                    folder, discovered, force_hash=(job_type == str(JobType.FULL_SCAN))
                )
                work_items.extend(items)
                skipped += folder_skipped
                self._folders.mark_scanned(folder.folder_id)

            total = len(work_items)
            self._jobs.update_job_counts(
                job_id, total_items=total, skipped_items=skipped
            )
            self._update_snapshot(
                total=total,
                skipped=skipped,
                current_stage="processing" if total else "idle",
            )
            self._emit_progress()

            self._execute_work_items(job_id, work_items, skipped, started)
        except Exception as exc:
            logger.exception("Indexing job crashed", extra={"job_id": job_id})
            self._jobs.update_job_counts(
                job_id,
                status=str(JobStatus.FAILED),
                error_message=str(exc),
                finished=True,
            )
            self._update_snapshot(status=str(JobStatus.FAILED), current_stage="failed")
            self._emit_state(job_id, str(JobStatus.FAILED), str(exc))

    def _run_retry_job(self, job_id: str, docs: list[DocumentRecord]) -> None:
        started = time.monotonic()
        work_items: list[_WorkItem] = []
        skipped = 0

        for doc in docs:
            folder = self._folders.get_folder(doc.folder_id)
            if folder is None:
                skipped += 1
                continue
            path = Path(doc.path)
            if not path.is_file():
                self._documents.mark_status(
                    doc.document_id,
                    str(DocumentStatus.DELETED),
                    deleted=True,
                    clear_chunks=True,
                )
                skipped += 1
                continue
            try:
                st = path.stat()
                disc = DiscoveredFile(
                    path=str(path.resolve()),
                    path_key=str(path.resolve()).lower(),
                    file_ext=path.suffix.lower(),
                    file_size=int(st.st_size),
                    mtime_ns=int(st.st_mtime_ns),
                    os_file_id=None,
                )
                file_hash = compute_sha256(path)
                work_items.append(
                    _WorkItem(
                        folder=folder,
                        document=doc,
                        discovered=disc,
                        content_hash=file_hash,
                        action="retry",
                    )
                )
            except OSError as exc:
                self._documents.mark_status(
                    doc.document_id,
                    str(DocumentStatus.FAILED),
                    error_code="FILE_READ_FAILED",
                    error_message=str(exc),
                    increment_retry=True,
                )
                skipped += 1

        self._execute_work_items(job_id, work_items, skipped, started)

    def _reconcile_folder(
        self,
        folder: TrackedFolder,
        discovered: list[DiscoveredFile],
        *,
        force_hash: bool,
    ) -> tuple[list[_WorkItem], int]:
        existing_docs = self._documents.list_by_folder(folder.folder_id)
        by_path_key: dict[str, DocumentRecord] = {d.path_key: d for d in existing_docs}
        discovered_keys = {f.path_key for f in discovered}

        missing_docs: list[DocumentRecord] = [
            d
            for d in existing_docs
            if d.path_key not in discovered_keys
            and d.deleted_at is None
            and d.status != str(DocumentStatus.EXCLUDED)
        ]
        # Index missing docs by content_hash for rename/move detection.
        missing_by_hash: dict[str, list[DocumentRecord]] = {}
        for doc in missing_docs:
            if doc.content_hash:
                missing_by_hash.setdefault(doc.content_hash, []).append(doc)

        work_items: list[_WorkItem] = []
        skipped = 0
        matched_missing_ids: set[str] = set()

        for item in discovered:
            if self._cancel_event.is_set():
                break

            existing = by_path_key.get(item.path_key)
            if existing is not None and existing.deleted_at is None:
                # Respect manual user exclusions during normal/full folder scans.
                if (
                    existing.status == str(DocumentStatus.EXCLUDED)
                    and existing.error_code == "USER_EXCLUDED"
                ):
                    skipped += 1
                    continue

                needs_hash = (
                    force_hash
                    or existing.content_hash is None
                    or existing.file_size != item.file_size
                    or existing.mtime_ns != item.mtime_ns
                    or existing.status
                    not in (str(DocumentStatus.INDEXED), str(DocumentStatus.EMPTY_TEXT))
                )
                if not needs_hash:
                    self._documents.touch_seen(
                        existing.document_id,
                        file_size=item.file_size,
                        mtime_ns=item.mtime_ns,
                        os_file_id=item.os_file_id,
                    )
                    skipped += 1
                    continue

                try:
                    file_hash = compute_sha256(Path(item.path))
                except OSError as exc:
                    self._documents.mark_status(
                        existing.document_id,
                        str(DocumentStatus.FAILED),
                        error_code="HASH_READ_FAILED",
                        error_message=str(exc),
                        increment_retry=True,
                    )
                    continue

                # Avoid reprocessing if only mtime changed while content hash is identical
                # (also skip unchanged non-retryable CORRUPTED_TEXT_ENCODING PDFs during incremental scans).
                if existing.content_hash == file_hash and (
                    existing.status
                    in (str(DocumentStatus.INDEXED), str(DocumentStatus.EMPTY_TEXT))
                    or (
                        not force_hash
                        and existing.status == str(DocumentStatus.FAILED)
                        and existing.error_code == "CORRUPTED_TEXT_ENCODING"
                    )
                ):
                    if existing.status != str(DocumentStatus.FAILED):
                        self._documents.touch_seen(
                            existing.document_id,
                            file_size=item.file_size,
                            mtime_ns=item.mtime_ns,
                            os_file_id=item.os_file_id,
                        )
                    skipped += 1
                    continue

                work_items.append(
                    _WorkItem(
                        folder=folder,
                        document=existing,
                        discovered=item,
                        content_hash=file_hash,
                        action="reindex",
                    )
                )
                continue

            # New path (could be brand-new OR renamed/moved from a missing path).
            try:
                file_hash = compute_sha256(Path(item.path))
            except OSError as exc:
                logger.warning("Cannot hash discovered file", extra={"path": item.path, "err": str(exc)})
                continue

            candidates = [
                c
                for c in missing_by_hash.get(file_hash, [])
                if c.document_id not in matched_missing_ids
            ]
            if candidates:
                # Prefer matching OS file ID (inode) if multiple copies share the same hash.
                candidates.sort(
                    key=lambda c: 0 if (item.os_file_id and c.os_file_id == item.os_file_id) else 1
                )
                renamed_doc = candidates[0]
                matched_missing_ids.add(renamed_doc.document_id)
                old_path = renamed_doc.path
                self._documents.apply_rename(
                    renamed_doc.document_id,
                    new_path=item.path,
                    new_path_key=item.path_key,
                    file_size=item.file_size,
                    mtime_ns=item.mtime_ns,
                    os_file_id=item.os_file_id,
                )
                self._events.record(
                    event_type="renamed",
                    document_id=renamed_doc.document_id,
                    folder_id=folder.folder_id,
                    path=item.path,
                    old_path=old_path,
                    dedup_key=f"renamed:{item.path_key}:{file_hash[:12]}",
                )
                skipped += 1
                continue

            if existing is not None and existing.deleted_at is not None:
                # File reappeared at a previously deleted path.
                work_items.append(
                    _WorkItem(
                        folder=folder,
                        document=existing,
                        discovered=item,
                        content_hash=file_hash,
                        action="reindex",
                    )
                )
            else:
                new_doc = self._documents.create_document(
                    folder_id=folder.folder_id,
                    path=item.path,
                    path_key=item.path_key,
                    file_size=item.file_size,
                    mtime_ns=item.mtime_ns,
                    os_file_id=item.os_file_id,
                    content_hash=file_hash,
                    status=DocumentStatus.PENDING,
                )
                work_items.append(
                    _WorkItem(
                        folder=folder,
                        document=new_doc,
                        discovered=item,
                        content_hash=file_hash,
                        action="index",
                    )
                )

        # Handle unmatched missing documents: deleted vs excluded by updated rules.
        for doc in missing_docs:
            if doc.document_id in matched_missing_ids:
                continue
            still_on_disk = os.path.isfile(doc.path)
            if still_on_disk:
                self._documents.mark_status(
                    doc.document_id,
                    str(DocumentStatus.EXCLUDED),
                    clear_chunks=True,
                )
                col = self._active_collection()
                if col and self._vectors is not None:
                    self._vectors.delete_document(col, doc.document_id)
                self._events.record(
                    event_type="excluded",
                    document_id=doc.document_id,
                    folder_id=folder.folder_id,
                    path=doc.path,
                    dedup_key=f"excluded:{doc.path_key}",
                )
            else:
                self._documents.mark_status(
                    doc.document_id,
                    str(DocumentStatus.DELETED),
                    deleted=True,
                    clear_chunks=True,
                )
                col = self._active_collection()
                if col and self._vectors is not None:
                    self._vectors.delete_document(col, doc.document_id)
                self._events.record(
                    event_type="deleted",
                    document_id=doc.document_id,
                    folder_id=folder.folder_id,
                    path=doc.path,
                    dedup_key=f"deleted:{doc.path_key}",
                )

        return work_items, skipped

    def _execute_work_items(
        self,
        job_id: str,
        work_items: list[_WorkItem],
        skipped: int,
        started: float,
    ) -> None:
        processed = 0
        succeeded = 0
        failed = 0
        last_emit = 0.0

        for item in work_items:
            if self._wait_if_paused():
                self._finish_job(
                    job_id, JobStatus.CANCELLED, processed, succeeded, failed, skipped, started
                )
                return

            doc = item.document
            disc = item.discovered
            assert disc is not None
            item_start = time.monotonic()

            self._documents.mark_status(doc.document_id, str(DocumentStatus.INDEXING))
            self._update_snapshot(current_file=disc.path, current_stage="parsing")
            now = time.monotonic()
            if now - last_emit >= _PROGRESS_INTERVAL_SEC:
                self._emit_progress()
                last_emit = now

            try:
                parser = self._parsers.get_for_path(Path(disc.path))
                if item.skip_encoding_check and parser.name == "pymupdf":
                    segments = list(
                        parser.iter_segments(Path(disc.path), skip_encoding_check=True)  # type: ignore[call-arg]
                    )
                else:
                    segments = list(parser.iter_segments(Path(disc.path)))

                self._update_snapshot(current_stage="chunking")
                chunks = list(
                    self._chunker.chunk(
                        segments,
                        chunk_size=item.folder.options.chunk_size,
                        chunk_overlap=item.folder.options.chunk_overlap,
                    )
                )

                page_count: int | None = None
                title: str | None = None
                if segments:
                    first_meta = segments[0].metadata
                    if isinstance(first_meta.get("page_count"), int):
                        page_count = first_meta["page_count"]
                    if isinstance(first_meta.get("doc_title"), str):
                        title = first_meta["doc_title"]

                new_version = doc.active_version + 1
                used_embedding_profile: str | None = None
                vector_collection = self._active_collection()
                if (
                    chunks
                    and vector_collection is not None
                    and self._embedder is not None
                    and self._vectors is not None
                    and self._embedder.is_available()
                ):
                    self._update_snapshot(current_stage="embedding")
                    self._vectors.ensure_collection(vector_collection, self._embedder.dimension)
                    vectors = self._embedder.embed_documents(
                        [c.text for c in chunks],
                        batch_size=self._embed_batch_size,
                    )
                    modified_ts = int(disc.mtime_ns // 1_000_000_000)
                    points = [
                        VectorPoint(
                            point_id=deterministic_chunk_id(
                                doc.document_id, new_version, c.chunk_index, c.text_hash
                            ),
                            vector=vec,
                            payload={
                                "document_id": doc.document_id,
                                "version": new_version,
                                "chunk_index": c.chunk_index,
                                "folder_id": doc.folder_id,
                                "file_ext": disc.file_ext,
                                "mtime_ns": disc.mtime_ns,
                                "modified_at_ts": modified_ts,
                            },
                        )
                        for c, vec in zip(chunks, vectors, strict=True)
                    ]
                    self._vectors.upsert(vector_collection, points)
                    used_embedding_profile = self._embedder.profile_id

                chunk_count = self._documents.stage_and_commit_version(
                    document_id=doc.document_id,
                    filename=Path(disc.path).name,
                    new_version=new_version,
                    content_hash=item.content_hash or "",
                    file_size=disc.file_size,
                    mtime_ns=disc.mtime_ns,
                    parser_name=parser.name,
                    title=title,
                    page_count=page_count,
                    chunks=chunks,
                    embedding_profile=used_embedding_profile,
                )
                if vector_collection is not None and self._vectors is not None:
                    # Drop any superseded old-version points after SQLite commit succeeds.
                    self._vectors.delete_document(
                        vector_collection,
                        doc.document_id,
                        exclude_version=new_version if used_embedding_profile else None,
                    )
                duration_ms = int((time.monotonic() - item_start) * 1000)
                self._jobs.record_job_item(
                    job_id=job_id,
                    document_id=doc.document_id,
                    action=item.action,
                    status="succeeded",
                    duration_ms=duration_ms,
                )
                self._events.record(
                    event_type="indexed",
                    document_id=doc.document_id,
                    folder_id=doc.folder_id,
                    path=disc.path,
                    dedup_key=f"indexed:{disc.path_key}:v{new_version}",
                    details={"chunks": chunk_count, "parser": parser.name, "empty": chunk_count == 0},
                )
                succeeded += 1
            except DocumentParseError as exc:
                duration_ms = int((time.monotonic() - item_start) * 1000)
                self._documents.mark_status(
                    doc.document_id,
                    str(DocumentStatus.FAILED),
                    error_code=exc.code,
                    error_message=exc.message,
                    increment_retry=True,
                )
                self._jobs.record_job_item(
                    job_id=job_id,
                    document_id=doc.document_id,
                    action=item.action,
                    status="failed",
                    error_code=exc.code,
                    error_message=exc.message,
                    duration_ms=duration_ms,
                )
                self._events.record(
                    event_type="failed",
                    document_id=doc.document_id,
                    folder_id=doc.folder_id,
                    path=disc.path,
                    details={"error_code": exc.code, "message": exc.message},
                )
                failed += 1
            except Exception as exc:
                duration_ms = int((time.monotonic() - item_start) * 1000)
                logger.exception("Unexpected indexing error", extra={"path": disc.path})
                self._documents.mark_status(
                    doc.document_id,
                    str(DocumentStatus.FAILED),
                    error_code="INDEXING_ERROR",
                    error_message=str(exc),
                    increment_retry=True,
                )
                self._jobs.record_job_item(
                    job_id=job_id,
                    document_id=doc.document_id,
                    action=item.action,
                    status="failed",
                    error_code="INDEXING_ERROR",
                    error_message=str(exc),
                    duration_ms=duration_ms,
                )
                self._events.record(
                    event_type="failed",
                    document_id=doc.document_id,
                    folder_id=doc.folder_id,
                    path=disc.path,
                    details={"error_code": "INDEXING_ERROR", "message": str(exc)},
                )
                failed += 1

            processed += 1
            elapsed = max(0.001, time.monotonic() - started)
            docs_per_min = round((processed / elapsed) * 60.0, 1)
            self._update_snapshot(
                processed=processed,
                succeeded=succeeded,
                failed=failed,
                skipped=skipped,
                docs_per_min=docs_per_min,
            )
            self._jobs.update_job_counts(
                job_id,
                processed_items=processed,
                succeeded_items=succeeded,
                failed_items=failed,
                skipped_items=skipped,
            )
            now = time.monotonic()
            if now - last_emit >= _PROGRESS_INTERVAL_SEC or processed == len(work_items):
                self._emit_progress()
                last_emit = now

        self._finish_job(
            job_id, JobStatus.COMPLETED, processed, succeeded, failed, skipped, started
        )

    def _finish_job(
        self,
        job_id: str,
        status: JobStatus,
        processed: int,
        succeeded: int,
        failed: int,
        skipped: int,
        started: float,
    ) -> None:
        elapsed = max(0.001, time.monotonic() - started)
        docs_per_min = round((processed / elapsed) * 60.0, 1) if processed else 0.0
        self._jobs.update_job_counts(
            job_id,
            status=str(status),
            processed_items=processed,
            succeeded_items=succeeded,
            failed_items=failed,
            skipped_items=skipped,
            finished=True,
        )
        self._update_snapshot(
            status=str(status),
            processed=processed,
            succeeded=succeeded,
            failed=failed,
            skipped=skipped,
            current_file=None,
            current_stage="idle",
            docs_per_min=docs_per_min,
        )
        self._emit_progress()
        self._emit_state(
            job_id,
            str(status),
            f"Job {status}: {succeeded} indexed, {failed} failed, {skipped} skipped.",
        )

    def _update_snapshot(self, **kwargs: Any) -> None:
        with self._lock:
            self._snapshot.update(kwargs)

    def _emit_progress(self) -> None:
        with self._lock:
            payload = dict(self._snapshot)
        self._notifier("indexing.progress", payload)

    def _emit_state(self, job_id: str, status: str, message: str) -> None:
        self._notifier(
            "indexing.job_state",
            {"job_id": job_id, "status": status, "message": message},
        )
