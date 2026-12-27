"""Integration tests for IndexingOrchestrator + SQLite + FTS5 + crash recovery."""

from __future__ import annotations

import os
import time
from pathlib import Path

import pymupdf as fitz

from lkde.application.indexing import IndexingOrchestrator
from lkde.domain.models import DocumentStatus, JobStatus, JobType
from lkde.infrastructure.chunking.recursive import RecursiveStructureChunker
from lkde.infrastructure.parsers.registry import build_default_parser_registry
from lkde.infrastructure.storage.sqlite.connection import SqliteDatabase
from lkde.infrastructure.storage.sqlite.migrations import apply_migrations
from lkde.infrastructure.storage.sqlite.repositories import (
    DocumentRepository,
    EventRepository,
    FolderRepository,
    JobRepository,
)


def _setup_engine(tmp_path: Path):
    db = SqliteDatabase(tmp_path / "db" / "lkde.sqlite")
    apply_migrations(db)
    folders = FolderRepository(db)
    docs = DocumentRepository(db)
    jobs = JobRepository(db)
    events = EventRepository(db)
    notifications: list[tuple[str, dict]] = []
    indexer = IndexingOrchestrator(
        folders=folders,
        documents=docs,
        jobs=jobs,
        events=events,
        parser_registry=build_default_parser_registry(),
        chunker=RecursiveStructureChunker(),
        notifier=lambda m, p: notifications.append((m, p)),
    )
    return db, folders, docs, jobs, events, indexer, notifications


def _wait_job(indexer: IndexingOrchestrator) -> dict:
    indexer.wait_for_idle(timeout=10.0)
    return indexer.get_status()


def test_full_lifecycle_hash_rename_update_delete_exclude_and_retry(tmp_path: Path) -> None:
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()

    # Valid English/Persian TXT, Markdown, valid PDF, blank PDF, corrupt PDF
    txt_file = docs_dir / "notes.txt"
    txt_file.write_text("Battery thermal management and كتاب\n", encoding="utf-8")

    md_file = docs_dir / "guide.md"
    md_file.write_text("# Retrieval\n\nHybrid search merges BM25 and dense vectors.\n", encoding="utf-8")

    pdf_file = docs_dir / "report.pdf"
    pdf = fitz.open()
    page = pdf.new_page()
    page.insert_text((72, 72), "Reciprocal rank fusion combines ranked lists cleanly.")
    pdf.save(str(pdf_file))
    pdf.close()

    blank_pdf = docs_dir / "scanned.pdf"
    blank = fitz.open()
    blank.new_page()
    blank.save(str(blank_pdf))
    blank.close()

    bad_pdf = docs_dir / "broken.pdf"
    bad_pdf.write_bytes(b"corrupt")

    # Office temp lock file must be ignored
    (docs_dir / "~$temp.docx").write_text("ignore me", encoding="utf-8")

    db, folders, docs, jobs, _events, indexer, notifications = _setup_engine(tmp_path)
    try:
        folder = folders.add_folder(str(docs_dir))

        # 1. Initial scan indexes valid files, marks blank PDF empty_text, isolates corrupt PDF
        indexer.start(job_type=JobType.INCREMENTAL)
        status = _wait_job(indexer)
        assert status["status"] == str(JobStatus.COMPLETED)
        assert status["succeeded"] == 4  # txt, md, report.pdf, scanned.pdf
        assert status["failed"] == 1     # broken.pdf
        assert any(m == "indexing.progress" for m, _ in notifications)

        by_name = {d.filename: d for d in docs.list_by_folder(folder.folder_id)}
        assert by_name["notes.txt"].status == str(DocumentStatus.INDEXED)
        assert by_name["notes.txt"].active_version == 1
        assert by_name["scanned.pdf"].status == str(DocumentStatus.EMPTY_TEXT)
        assert by_name["broken.pdf"].status == str(DocumentStatus.FAILED)
        assert "~$temp.docx" not in by_name

        # Aggregate stats separate indexed (with text) from empty_text (image-only PDFs)
        stats = docs.get_aggregate_stats()
        assert stats["indexed_documents"] == 3
        assert stats["empty_text_documents"] == 1
        assert docs.list_documents(status="empty_text")["total"] == 1
        assert docs.list_documents(search="notes")["total"] == 1

        # FTS5 finds normalized Persian word ('کتاب' even though file had Arabic 'كتاب')
        with db.read() as conn:
            hits = conn.execute(
                "SELECT chunk_id FROM chunks_fts WHERE chunks_fts MATCH 'کتاب'"
            ).fetchall()
            assert len(hits) == 1

        # 2. Touch mtime WITHOUT changing content -> must NOT reprocess or bump version!
        orig_mtime = txt_file.stat().st_mtime
        os.utime(txt_file, (orig_mtime + 10, orig_mtime + 10))
        indexer.start(job_type=JobType.INCREMENTAL)
        status = _wait_job(indexer)
        assert status["succeeded"] == 0
        assert docs.get_by_id(by_name["notes.txt"].document_id).active_version == 1

        # 3. Rename guide.md -> handbook.md -> preserves document_id & version, updates FTS filename
        orig_md_id = by_name["guide.md"].document_id
        handbook = docs_dir / "handbook.md"
        md_file.rename(handbook)
        indexer.start(job_type=JobType.INCREMENTAL)
        _wait_job(indexer)
        renamed_doc = docs.get_by_id(orig_md_id)
        assert renamed_doc is not None
        assert renamed_doc.filename == "handbook.md"
        assert renamed_doc.active_version == 1
        with db.read() as conn:
            fts_row = conn.execute(
                "SELECT filename FROM chunks_fts WHERE document_id = ?", (orig_md_id,)
            ).fetchone()
            assert fts_row["filename"] == "handbook.md"

        # 4. Modify content -> bumps active_version and atomically replaces FTS content
        txt_file.write_text("Updated lithium anode degradation analysis.\n", encoding="utf-8")
        time.sleep(0.01)
        indexer.start(job_type=JobType.FULL_SCAN)
        _wait_job(indexer)
        updated_txt = docs.get_by_id(by_name["notes.txt"].document_id)
        assert updated_txt.active_version == 2
        with db.read() as conn:
            old_hits = conn.execute(
                "SELECT chunk_id FROM chunks_fts WHERE chunks_fts MATCH 'thermal'"
            ).fetchall()
            new_hits = conn.execute(
                "SELECT chunk_id FROM chunks_fts WHERE chunks_fts MATCH 'lithium'"
            ).fetchall()
            assert len(old_hits) == 0
            assert len(new_hits) == 1
            # No stale inactive chunks left behind
            stale = conn.execute("SELECT COUNT(*) AS c FROM chunks WHERE is_active = 0").fetchone()
            assert int(stale["c"]) == 0

        # 5. Repair corrupt PDF and retry_failed
        fixed = fitz.open()
        fp = fixed.new_page()
        fp.insert_text((72, 72), "Recovered PDF content after repair.")
        fixed.save(str(bad_pdf))
        fixed.close()
        indexer.retry_failed()
        status = _wait_job(indexer)
        assert status["succeeded"] == 1
        assert docs.list_failed()["total"] == 0

        # 6. Delete file -> marked deleted and chunks cleared
        pdf_file.unlink()
        indexer.start(job_type=JobType.INCREMENTAL)
        _wait_job(indexer)
        deleted_doc = docs.get_by_id(by_name["report.pdf"].document_id)
        assert deleted_doc.status == str(DocumentStatus.DELETED)
        assert deleted_doc.chunk_count == 0

        # 7. Exclude .md extension -> handbook.md still on disk -> marked excluded, chunks cleared
        folders.update_folder(folder.folder_id, extensions=[".pdf", ".txt"])
        indexer.start(job_type=JobType.INCREMENTAL)
        _wait_job(indexer)
        excluded_doc = docs.get_by_id(orig_md_id)
        assert excluded_doc.status == str(DocumentStatus.EXCLUDED)
        assert excluded_doc.chunk_count == 0

        # 8. Crash recovery clears stuck jobs, staged chunks, and indexing docs
        stuck_job = jobs.create_job(job_type=str(JobType.INCREMENTAL))
        docs.mark_status(updated_txt.document_id, str(DocumentStatus.INDEXING))
        with db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO chunks (
                    chunk_id, document_id, version, is_active, chunk_index,
                    text, normalized_text, text_hash, token_count, char_count,
                    location_json, metadata_json, created_at
                ) VALUES ('orphan-1', ?, 99, 0, 0, 'x', 'x', 'h', 1, 1, '{}', '{}', 'now')
                """,
                (updated_txt.document_id,),
            )
        recovery = jobs.recover_after_crash()
        assert recovery["interrupted_jobs"] == 1
        assert recovery["removed_staged_chunks"] == 1
        assert recovery["reset_documents"] == 1
        assert docs.get_by_id(updated_txt.document_id).status == str(DocumentStatus.PENDING)
        assert jobs.get_latest_job()["job_id"] == stuck_job
        assert jobs.get_latest_job()["status"] == str(JobStatus.INTERRUPTED)

        # 9. Manual unindex sets USER_EXCLUDED and survives subsequent full_scan; explicit reindex restores it
        indexer.reindex_document(updated_txt.document_id)
        _wait_job(indexer)
        assert docs.get_by_id(updated_txt.document_id).status == str(DocumentStatus.INDEXED)

        indexer.unindex_document(updated_txt.document_id)
        unindexed = docs.get_by_id(updated_txt.document_id)
        assert unindexed.status == str(DocumentStatus.EXCLUDED)
        assert unindexed.error_code == "USER_EXCLUDED"
        assert unindexed.chunk_count == 0

        indexer.start(job_type=JobType.FULL_SCAN)
        _wait_job(indexer)
        assert docs.get_by_id(updated_txt.document_id).status == str(DocumentStatus.EXCLUDED)

        indexer.reindex_document(updated_txt.document_id)
        _wait_job(indexer)
        assert docs.get_by_id(updated_txt.document_id).status == str(DocumentStatus.INDEXED)
    finally:
        indexer.shutdown()
        db.close()
