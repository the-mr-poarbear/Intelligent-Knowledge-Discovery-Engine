"""Ordered SQLite schema migrations."""

from __future__ import annotations

from datetime import datetime, timezone

from lkde.infrastructure.storage.sqlite.connection import SqliteDatabase

MIGRATION_V1_SQL = """
CREATE TABLE IF NOT EXISTS app_settings (
    key          TEXT PRIMARY KEY,
    value_json   TEXT NOT NULL,
    updated_at   TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS tracked_folders (
    folder_id        TEXT PRIMARY KEY,
    path             TEXT NOT NULL UNIQUE,
    path_key         TEXT NOT NULL UNIQUE,
    display_name     TEXT NOT NULL,
    extensions_json  TEXT NOT NULL,
    exclude_globs    TEXT NOT NULL DEFAULT '[]',
    options_json     TEXT NOT NULL DEFAULT '{}',
    is_enabled       INTEGER NOT NULL DEFAULT 1,
    last_scan_at     TEXT,
    created_at       TEXT NOT NULL,
    updated_at       TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS documents (
    document_id       TEXT PRIMARY KEY,
    folder_id         TEXT NOT NULL REFERENCES tracked_folders(folder_id) ON DELETE CASCADE,
    path              TEXT NOT NULL,
    path_key          TEXT NOT NULL UNIQUE,
    filename          TEXT NOT NULL,
    file_ext          TEXT NOT NULL,
    file_size         INTEGER NOT NULL,
    mtime_ns          INTEGER NOT NULL,
    os_file_id        TEXT,
    content_hash      TEXT,
    title             TEXT,
    page_count        INTEGER,
    status            TEXT NOT NULL,
    active_version    INTEGER NOT NULL DEFAULT 0,
    chunk_count       INTEGER NOT NULL DEFAULT 0,
    parser_name       TEXT,
    embedding_profile TEXT,
    error_code        TEXT,
    error_message     TEXT,
    retry_count       INTEGER NOT NULL DEFAULT 0,
    last_seen_at      TEXT NOT NULL,
    indexed_at        TEXT,
    deleted_at        TEXT,
    created_at        TEXT NOT NULL,
    updated_at        TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_documents_folder_status ON documents(folder_id, status);
CREATE INDEX IF NOT EXISTS idx_documents_content_hash  ON documents(content_hash) WHERE content_hash IS NOT NULL;
CREATE INDEX IF NOT EXISTS idx_documents_file_ext      ON documents(file_ext);
CREATE INDEX IF NOT EXISTS idx_documents_mtime         ON documents(mtime_ns);

CREATE TABLE IF NOT EXISTS chunks (
    chunk_id         TEXT PRIMARY KEY,
    document_id      TEXT NOT NULL REFERENCES documents(document_id) ON DELETE CASCADE,
    version          INTEGER NOT NULL,
    is_active        INTEGER NOT NULL DEFAULT 0,
    chunk_index      INTEGER NOT NULL,
    text             TEXT NOT NULL,
    normalized_text  TEXT NOT NULL,
    text_hash        TEXT NOT NULL,
    token_count      INTEGER NOT NULL,
    char_count       INTEGER NOT NULL,
    location_json    TEXT NOT NULL,
    metadata_json    TEXT NOT NULL DEFAULT '{}',
    created_at       TEXT NOT NULL,
    UNIQUE(document_id, version, chunk_index)
);

CREATE INDEX IF NOT EXISTS idx_chunks_doc_version ON chunks(document_id, version, is_active);
CREATE INDEX IF NOT EXISTS idx_chunks_active      ON chunks(is_active) WHERE is_active = 1;

CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    chunk_id UNINDEXED,
    document_id UNINDEXED,
    filename,
    normalized_text,
    tokenize = 'unicode61 remove_diacritics 2'
);

CREATE TABLE IF NOT EXISTS indexing_jobs (
    job_id           TEXT PRIMARY KEY,
    job_type         TEXT NOT NULL,
    folder_id        TEXT REFERENCES tracked_folders(folder_id) ON DELETE SET NULL,
    status           TEXT NOT NULL,
    total_items      INTEGER NOT NULL DEFAULT 0,
    processed_items  INTEGER NOT NULL DEFAULT 0,
    succeeded_items  INTEGER NOT NULL DEFAULT 0,
    failed_items     INTEGER NOT NULL DEFAULT 0,
    skipped_items    INTEGER NOT NULL DEFAULT 0,
    options_json     TEXT NOT NULL DEFAULT '{}',
    error_message    TEXT,
    started_at       TEXT,
    finished_at      TEXT,
    created_at       TEXT NOT NULL,
    updated_at       TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS indexing_job_items (
    job_id           TEXT NOT NULL REFERENCES indexing_jobs(job_id) ON DELETE CASCADE,
    document_id      TEXT NOT NULL REFERENCES documents(document_id) ON DELETE CASCADE,
    action           TEXT NOT NULL,
    status           TEXT NOT NULL,
    attempts         INTEGER NOT NULL DEFAULT 0,
    error_code       TEXT,
    error_message    TEXT,
    duration_ms      INTEGER,
    updated_at       TEXT NOT NULL,
    PRIMARY KEY (job_id, document_id)
);

CREATE TABLE IF NOT EXISTS document_events (
    event_id         INTEGER PRIMARY KEY AUTOINCREMENT,
    document_id      TEXT REFERENCES documents(document_id) ON DELETE SET NULL,
    folder_id        TEXT REFERENCES tracked_folders(folder_id) ON DELETE SET NULL,
    event_type       TEXT NOT NULL,
    path             TEXT NOT NULL,
    old_path         TEXT,
    dedup_key        TEXT NOT NULL,
    is_notified      INTEGER NOT NULL DEFAULT 0,
    is_acknowledged  INTEGER NOT NULL DEFAULT 0,
    details_json     TEXT NOT NULL DEFAULT '{}',
    created_at       TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_events_unacked ON document_events(is_acknowledged, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_events_dedup   ON document_events(dedup_key, created_at DESC);
"""

MIGRATION_V2_SQL = """
CREATE TABLE IF NOT EXISTS eval_datasets (
    dataset_id     TEXT PRIMARY KEY,
    name           TEXT NOT NULL,
    source         TEXT NOT NULL,
    folder_path    TEXT,
    folder_id      TEXT,
    query_count    INTEGER NOT NULL DEFAULT 0,
    doc_count      INTEGER NOT NULL DEFAULT 0,
    metadata_json  TEXT NOT NULL DEFAULT '{}',
    created_at     TEXT NOT NULL,
    updated_at     TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS eval_queries (
    dataset_id     TEXT NOT NULL REFERENCES eval_datasets(dataset_id) ON DELETE CASCADE,
    query_id       TEXT NOT NULL,
    query_text     TEXT NOT NULL,
    PRIMARY KEY (dataset_id, query_id)
);

CREATE TABLE IF NOT EXISTS eval_qrels (
    dataset_id     TEXT NOT NULL REFERENCES eval_datasets(dataset_id) ON DELETE CASCADE,
    query_id       TEXT NOT NULL,
    doc_ref        TEXT NOT NULL,
    relevance      INTEGER NOT NULL,
    PRIMARY KEY (dataset_id, query_id, doc_ref)
);

CREATE INDEX IF NOT EXISTS idx_eval_qrels_dataset ON eval_qrels(dataset_id, query_id);

CREATE TABLE IF NOT EXISTS eval_runs (
    run_id          TEXT PRIMARY KEY,
    dataset_id      TEXT NOT NULL REFERENCES eval_datasets(dataset_id) ON DELETE CASCADE,
    label           TEXT NOT NULL,
    mode            TEXT NOT NULL,
    relevance_mode  TEXT NOT NULL,
    k               INTEGER NOT NULL DEFAULT 10,
    config_json     TEXT NOT NULL DEFAULT '{}',
    metrics_json    TEXT NOT NULL DEFAULT '{}',
    perf_json       TEXT NOT NULL DEFAULT '{}',
    created_at      TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_eval_runs_dataset ON eval_runs(dataset_id, created_at DESC);

CREATE TABLE IF NOT EXISTS eval_results (
    run_id          TEXT NOT NULL REFERENCES eval_runs(run_id) ON DELETE CASCADE,
    query_id        TEXT NOT NULL,
    query_text      TEXT NOT NULL,
    recall          REAL NOT NULL,
    precision       REAL NOT NULL,
    rr              REAL NOT NULL,
    ndcg            REAL NOT NULL,
    latency_ms      REAL NOT NULL,
    hits_json       TEXT NOT NULL DEFAULT '[]',
    PRIMARY KEY (run_id, query_id)
);
"""

MIGRATIONS: tuple[tuple[int, str], ...] = (
    (1, MIGRATION_V1_SQL),
    (2, MIGRATION_V2_SQL),
)


def apply_migrations(db: SqliteDatabase) -> int:
    """Run any pending schema migrations and return the latest applied version."""
    with db.transaction() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS schema_migrations (
                version    INTEGER PRIMARY KEY,
                applied_at TEXT NOT NULL
            );
            """
        )
        rows = conn.execute("SELECT version FROM schema_migrations").fetchall()
        applied = {int(r["version"]) for r in rows}
        now = datetime.now(timezone.utc).isoformat()

        latest = max(applied, default=0)
        for version, sql in MIGRATIONS:
            if version in applied:
                continue
            # executescript auto-commits in sqlite3, so execute statements cleanly inside tx.
            for statement in _split_sql_statements(sql):
                conn.execute(statement)
            conn.execute(
                "INSERT INTO schema_migrations (version, applied_at) VALUES (?, ?)",
                (version, now),
            )
            latest = max(latest, version)
        return latest


def _split_sql_statements(script: str) -> list[str]:
    statements: list[str] = []
    for raw in script.split(";"):
        stmt = raw.strip()
        if stmt:
            statements.append(stmt + ";")
    return statements
