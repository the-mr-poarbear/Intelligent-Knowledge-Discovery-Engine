"""Unit and integration tests for Phase 5 reliability (Watchdog, dedup, consistency)."""

from __future__ import annotations

import os
import threading
import time
from pathlib import Path

from lkde.application.change_monitor import ChangeMonitorService
from lkde.application.consistency import ConsistencyChecker
from lkde.application.indexing import IndexingOrchestrator
from lkde.domain.models import DocumentStatus
from lkde.infrastructure.chunking.recursive import RecursiveStructureChunker
from lkde.infrastructure.parsers.registry import build_default_parser_registry
from lkde.infrastructure.storage.qdrant.store import QdrantLocalVectorStore
from lkde.infrastructure.storage.sqlite.connection import SqliteDatabase
from lkde.infrastructure.storage.sqlite.migrations import apply_migrations
from lkde.infrastructure.storage.sqlite.repositories import (
    DocumentRepository,
    EventRepository,
    FolderRepository,
    JobRepository,
)
from lkde.infrastructure.watcher.monitor import (
    FsChangeEvent,
    WatchdogFolderMonitor,
    _DebouncedEventBuffer,
)
from lkde.ports.vector_store import VectorPoint


def test_debounced_buffer_coalesces_bursts_and_drops_temp_files() -> None:
    batches: list[list[FsChangeEvent]] = []
    done = threading.Event()

    def on_batch(items: list[FsChangeEvent]) -> None:
        batches.append(items)
        done.set()

    buf = _DebouncedEventBuffer(0.25, on_batch)
    try:
        # 5 rapid writes to the same file -> 1 modified event
        for _ in range(5):
            buf.push(FsChangeEvent("modified", "f1", r"C:\docs\a.txt"))
        # Ephemeral temp file created & deleted inside quiet window -> dropped
        buf.push(FsChangeEvent("created", "f1", r"C:\docs\tmp.txt"))
        buf.push(FsChangeEvent("deleted", "f1", r"C:\docs\tmp.txt"))

        assert done.wait(timeout=2.0)
        assert len(batches) == 1
        assert len(batches[0]) == 1
        assert batches[0][0].event_type == "modified"
        assert batches[0][0].path == r"C:\docs\a.txt"
    finally:
        buf.stop()


def test_change_monitor_dedup_timestamp_ignore_rename_and_delete(tmp_path: Path) -> None:
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    note = docs_dir / "note.txt"
    note.write_text("Initial thermal analysis content.", encoding="utf-8")

    db = SqliteDatabase(tmp_path / "db" / "lkde.sqlite")
    apply_migrations(db)
    folders = FolderRepository(db)
    docs = DocumentRepository(db)
    jobs = JobRepository(db)
    events = EventRepository(db)
    notifications: list[tuple[str, dict]] = []
    cleaned_vecs: list[str] = []

    indexer = IndexingOrchestrator(
        folders=folders,
        documents=docs,
        jobs=jobs,
        events=events,
        parser_registry=build_default_parser_registry(),
        chunker=RecursiveStructureChunker(),
        notifier=lambda _m, _p: None,
    )
    monitor = ChangeMonitorService(
        documents=docs,
        events=events,
        notifier=lambda m, p: notifications.append((m, p)),
        vector_cleanup=cleaned_vecs.append,
    )
    try:
        folder = folders.add_folder(str(docs_dir))
        indexer.start()
        indexer.wait_for_idle(timeout=10.0)
        doc_id = docs.list_by_folder(folder.folder_id)[0].document_id

        # 1. Timestamp-only touch -> hash matches -> zero notification
        mtime = note.stat().st_mtime
        os.utime(note, (mtime + 5, mtime + 5))
        c = monitor.handle_batch([FsChangeEvent("modified", folder.folder_id, str(note))])
        assert c["modified"] == 0
        assert notifications == []

        # 2. Real edit fired twice -> deduplicated to 1 unacked notification
        note.write_text("Updated thermal runaway safety notes.", encoding="utf-8")
        monitor.handle_batch([FsChangeEvent("modified", folder.folder_id, str(note))])
        monitor.handle_batch([FsChangeEvent("modified", folder.folder_id, str(note))])
        assert len(notifications) == 1
        assert events.list_pending_changes()["total"] == 1
        assert docs.get_by_id(doc_id).status == str(DocumentStatus.MODIFIED)

        # 3. Live rename preserves document_id
        renamed = docs_dir / "note_renamed.txt"
        note.rename(renamed)
        monitor.handle_batch(
            [FsChangeEvent("renamed", folder.folder_id, str(renamed), old_path=str(note))]
        )
        assert docs.get_by_id(doc_id).filename == "note_renamed.txt"

        # 4. Delete clears chunks and invokes vector cleanup
        renamed.unlink()
        monitor.handle_batch([FsChangeEvent("deleted", folder.folder_id, str(renamed))])
        assert docs.get_by_id(doc_id).status == str(DocumentStatus.DELETED)
        assert doc_id in cleaned_vecs
    finally:
        indexer.shutdown()
        db.close()


def test_startup_consistency_check_and_orphan_repair(tmp_path: Path) -> None:
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    keep = docs_dir / "keep.txt"
    keep.write_text("Unchanged document content.", encoding="utf-8")
    edit = docs_dir / "edit.txt"
    edit.write_text("Original text before offline edit.", encoding="utf-8")
    move_src = docs_dir / "old_name.txt"
    move_src.write_text("Moved file unique content.", encoding="utf-8")
    gone = docs_dir / "gone.txt"
    gone.write_text("Will be deleted while app is closed.", encoding="utf-8")

    db = SqliteDatabase(tmp_path / "db" / "lkde.sqlite")
    apply_migrations(db)
    folders = FolderRepository(db)
    docs = DocumentRepository(db)
    jobs = JobRepository(db)
    events = EventRepository(db)
    vectors = QdrantLocalVectorStore(tmp_path / "qdrant")
    col = "chunks__test__4__v1"
    vectors.ensure_collection(col, 4)

    indexer = IndexingOrchestrator(
        folders=folders,
        documents=docs,
        jobs=jobs,
        events=events,
        parser_registry=build_default_parser_registry(),
        chunker=RecursiveStructureChunker(),
        notifier=lambda _m, _p: None,
    )
    checker = ConsistencyChecker(
        db=db,
        folders=folders,
        documents=docs,
        events=events,
        vectors=vectors,
        notifier=lambda _m, _p: None,
    )
    try:
        folder = folders.add_folder(str(docs_dir))
        indexer.start()
        indexer.wait_for_idle(timeout=10.0)
        moved_id = next(d.document_id for d in docs.list_by_folder(folder.folder_id) if d.filename == "old_name.txt")

        # Unchanged failed document must NOT be flagged modified or lose its error_code!
        docs.mark_status(
            keep_id := next(d.document_id for d in docs.list_by_folder(folder.folder_id) if d.filename == "keep.txt"),
            str(DocumentStatus.FAILED),
            error_code="CORRUPTED_TEXT_ENCODING",
            error_message="Garbled font CMap",
        )

        # Simulate offline changes while app was closed:
        time.sleep(0.02)
        edit.write_text("Completely new content written offline.", encoding="utf-8")
        move_src.rename(docs_dir / "new_name.txt")
        gone.unlink()
        (docs_dir / "brand_new.txt").write_text("Added offline.", encoding="utf-8")

        summary = checker.run_startup_check(active_collection=col)
        assert summary["unchanged"] == 1
        assert summary["modified"] == 1
        assert summary["renamed"] == 1
        assert summary["deleted"] == 1
        assert summary["created"] == 1
        assert docs.get_by_id(moved_id).filename == "new_name.txt"
        assert docs.get_by_id(keep_id).status == str(DocumentStatus.FAILED)
        assert docs.get_by_id(keep_id).error_code == "CORRUPTED_TEXT_ENCODING"

        # Inject orphan vector + uncommitted SQLite chunk and verify repair
        vectors.upsert(
            col,
            [
                VectorPoint(
                    point_id="00000000-0000-0000-0000-00000000cafe",
                    vector=[1.0, 0.0, 0.0, 0.0],
                    payload={"document_id": "missing-doc", "version": 1},
                )
            ],
        )
        with db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO chunks (
                    chunk_id, document_id, version, is_active, chunk_index,
                    text, normalized_text, text_hash, token_count, char_count,
                    location_json, metadata_json, created_at
                ) VALUES ('staged-x', ?, 99, 0, 0, 'x', 'x', 'h', 1, 1, '{}', '{}', 'now')
                """,
                (moved_id,),
            )

        bad_report = checker.verify_storage(collection=col, repair=False)
        assert bad_report["healthy"] is False
        assert bad_report["orphan_vectors"] == 1
        assert bad_report["uncommitted_chunks"] == 1

        fixed = checker.verify_storage(collection=col, repair=True)
        assert fixed["repaired_vectors"] == 1
        assert fixed["repaired_chunks"] == 1
        assert checker.verify_storage(collection=col, repair=False)["healthy"] is True
    finally:
        indexer.shutdown()
        vectors.close()
        db.close()


def test_watchdog_live_monitor_detects_real_file_create(tmp_path: Path) -> None:
    watch_dir = tmp_path / "watched"
    watch_dir.mkdir()
    db = SqliteDatabase(tmp_path / "db" / "lkde.sqlite")
    apply_migrations(db)
    folders = FolderRepository(db)
    folder = folders.add_folder(str(watch_dir))

    seen: list[FsChangeEvent] = []
    got = threading.Event()

    def on_batch(batch: list[FsChangeEvent]) -> None:
        seen.extend(batch)
        got.set()

    monitor = WatchdogFolderMonitor(on_batch=on_batch, debounce_seconds=0.25)
    try:
        monitor.sync_folders([folder], enabled=True, debounce_seconds=0.25)
        assert monitor.is_running() is True
        time.sleep(0.15)
        (watch_dir / "live.txt").write_text("Hello watchdog!", encoding="utf-8")
        # Ignored Office temp file should never trigger
        (watch_dir / "~$lock.docx").write_text("skip", encoding="utf-8")

        assert got.wait(timeout=3.0)
        assert any(e.path.endswith("live.txt") for e in seen)
        assert all("~$lock" not in e.path for e in seen)
    finally:
        monitor.stop()
        db.close()


def test_dismissed_created_file_persists_excluded_and_reindexes_all(tmp_path: Path) -> None:
    from lkde.application.engine import EngineService

    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    new_file = docs_dir / "dismissed.txt"
    new_file.write_text("Should stay excluded after Dismiss.", encoding="utf-8")

    service = EngineService()
    try:
        service.initialize(
            {"protocol_version": "1.0", "data_dir": str(tmp_path / "runtime")}
        )
        service.folders_add({"path": str(docs_dir)})
        service.watcher_run_consistency_check({})
        pending = service.watcher_get_pending_changes({})
        assert pending["total"] == 1

        # Dismiss persists the newly created file as USER_EXCLUDED
        ack = service.watcher_acknowledge_changes({"update_index": False})
        assert ack["dismissed_excluded"] == 1

        listed = service.documents_list({"status": "excluded"})
        assert listed["total"] == 1
        assert listed["items"][0]["error_code"] == "USER_EXCLUDED"

        # Subsequent consistency check does NOT re-alert for dismissed file
        again = service.watcher_run_consistency_check({})
        assert again["created"] == 0
        assert service.watcher_get_pending_changes({})["total"] == 0

        # Re-index all excluded restores it cleanly
        res = service.documents_reindex_excluded({})
        assert res["queued"] == 1
        assert service._indexer is not None
        service._indexer.wait_for_idle(timeout=10.0)
        indexed = service.documents_list({"status": "indexed"})
        assert indexed["total"] == 1
        assert indexed["items"][0]["filename"] == "dismissed.txt"
    finally:
        service.shutdown({})

