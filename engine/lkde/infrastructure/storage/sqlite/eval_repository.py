"""SQLite repository for Phase 6 evaluation datasets, queries, qrels, and runs."""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from typing import Any

from lkde.infrastructure.storage.sqlite.connection import SqliteDatabase


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class EvaluationRepository:
    def __init__(self, db: SqliteDatabase) -> None:
        self._db = db

    def upsert_dataset(
        self,
        *,
        dataset_id: str | None = None,
        name: str,
        source: str,
        folder_path: str | None = None,
        folder_id: str | None = None,
        metadata: dict[str, Any] | None = None,
        queries: list[dict[str, str]] | None = None,
        qrels: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        now = _utc_now()
        ds_id = dataset_id or str(uuid.uuid4())
        meta_json = json.dumps(metadata or {}, ensure_ascii=False)

        with self._db.transaction() as conn:
            existing = conn.execute(
                "SELECT dataset_id FROM eval_datasets WHERE dataset_id = ?", (ds_id,)
            ).fetchone()
            if existing is None:
                conn.execute(
                    """
                    INSERT INTO eval_datasets
                      (dataset_id, name, source, folder_path, folder_id,
                       query_count, doc_count, metadata_json, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, 0, 0, ?, ?, ?)
                    """,
                    (ds_id, name.strip(), source, folder_path, folder_id, meta_json, now, now),
                )
            else:
                conn.execute(
                    """
                    UPDATE eval_datasets
                    SET name = ?, source = ?, folder_path = ?, folder_id = ?,
                        metadata_json = ?, updated_at = ?
                    WHERE dataset_id = ?
                    """,
                    (name.strip(), source, folder_path, folder_id, meta_json, now, ds_id),
                )

            if queries is not None:
                conn.execute("DELETE FROM eval_queries WHERE dataset_id = ?", (ds_id,))
                conn.executemany(
                    "INSERT INTO eval_queries (dataset_id, query_id, query_text) VALUES (?, ?, ?)",
                    [(ds_id, str(q["query_id"]), str(q["query_text"])) for q in queries],
                )
            if qrels is not None:
                conn.execute("DELETE FROM eval_qrels WHERE dataset_id = ?", (ds_id,))
                conn.executemany(
                    """
                    INSERT OR REPLACE INTO eval_qrels (dataset_id, query_id, doc_ref, relevance)
                    VALUES (?, ?, ?, ?)
                    """,
                    [
                        (ds_id, str(r["query_id"]), str(r["doc_ref"]), int(r["relevance"]))
                        for r in qrels
                    ],
                )

            self._refresh_counts_conn(conn, ds_id, now)

        result = self.get_dataset(ds_id)
        assert result is not None
        return result

    def _refresh_counts_conn(self, conn: Any, dataset_id: str, now: str) -> None:
        q_cnt = int(
            conn.execute(
                "SELECT COUNT(*) AS c FROM eval_queries WHERE dataset_id = ?", (dataset_id,)
            ).fetchone()["c"]
        )
        d_cnt = int(
            conn.execute(
                "SELECT COUNT(DISTINCT doc_ref) AS c FROM eval_qrels WHERE dataset_id = ?",
                (dataset_id,),
            ).fetchone()["c"]
        )
        conn.execute(
            """
            UPDATE eval_datasets
            SET query_count = ?, doc_count = ?, updated_at = ?
            WHERE dataset_id = ?
            """,
            (q_cnt, d_cnt, now, dataset_id),
        )

    def link_dataset_folder(self, dataset_id: str, folder_id: str | None) -> None:
        with self._db.transaction() as conn:
            conn.execute(
                "UPDATE eval_datasets SET folder_id = ?, updated_at = ? WHERE dataset_id = ?",
                (folder_id, _utc_now(), dataset_id),
            )

    def list_datasets(self) -> list[dict[str, Any]]:
        with self._db.read() as conn:
            rows = conn.execute(
                """
                SELECT d.*,
                       (SELECT COUNT(*) FROM eval_runs r WHERE r.dataset_id = d.dataset_id) AS run_count
                FROM eval_datasets d
                ORDER BY d.updated_at DESC
                """
            ).fetchall()
        return [self._row_to_dataset(r) for r in rows]

    def get_dataset(self, dataset_id: str) -> dict[str, Any] | None:
        with self._db.read() as conn:
            row = conn.execute(
                """
                SELECT d.*,
                       (SELECT COUNT(*) FROM eval_runs r WHERE r.dataset_id = d.dataset_id) AS run_count
                FROM eval_datasets d
                WHERE d.dataset_id = ?
                """,
                (dataset_id,),
            ).fetchone()
        return self._row_to_dataset(row) if row is not None else None

    def get_dataset_by_folder_path(self, folder_path: str) -> dict[str, Any] | None:
        with self._db.read() as conn:
            row = conn.execute(
                """
                SELECT d.*,
                       (SELECT COUNT(*) FROM eval_runs r WHERE r.dataset_id = d.dataset_id) AS run_count
                FROM eval_datasets d
                WHERE LOWER(d.folder_path) = LOWER(?)
                LIMIT 1
                """,
                (folder_path,),
            ).fetchone()
        return self._row_to_dataset(row) if row is not None else None

    def delete_dataset(self, dataset_id: str) -> bool:
        with self._db.transaction() as conn:
            cur = conn.execute("DELETE FROM eval_datasets WHERE dataset_id = ?", (dataset_id,))
            return cur.rowcount > 0

    def add_query_with_qrels(
        self,
        *,
        dataset_id: str,
        query_text: str,
        relevant_doc_refs: list[dict[str, Any]],
        query_id: str | None = None,
    ) -> dict[str, Any]:
        qid = query_id or f"q-{uuid.uuid4().hex[:8]}"
        now = _utc_now()
        with self._db.transaction() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO eval_queries (dataset_id, query_id, query_text)
                VALUES (?, ?, ?)
                """,
                (dataset_id, qid, query_text.strip()),
            )
            conn.execute(
                "DELETE FROM eval_qrels WHERE dataset_id = ? AND query_id = ?",
                (dataset_id, qid),
            )
            for item in relevant_doc_refs:
                ref = str(item["doc_ref"]).strip()
                if not ref:
                    continue
                rel = max(0, min(2, int(item.get("relevance", 2))))
                conn.execute(
                    """
                    INSERT OR REPLACE INTO eval_qrels (dataset_id, query_id, doc_ref, relevance)
                    VALUES (?, ?, ?, ?)
                    """,
                    (dataset_id, qid, ref, rel),
                )
            self._refresh_counts_conn(conn, dataset_id, now)
        return {"dataset_id": dataset_id, "query_id": qid, "query_text": query_text.strip()}

    def delete_query(self, dataset_id: str, query_id: str) -> bool:
        now = _utc_now()
        with self._db.transaction() as conn:
            conn.execute(
                "DELETE FROM eval_qrels WHERE dataset_id = ? AND query_id = ?",
                (dataset_id, query_id),
            )
            cur = conn.execute(
                "DELETE FROM eval_queries WHERE dataset_id = ? AND query_id = ?",
                (dataset_id, query_id),
            )
            self._refresh_counts_conn(conn, dataset_id, now)
            return cur.rowcount > 0

    def get_queries_and_qrels(
        self, dataset_id: str
    ) -> tuple[list[dict[str, str]], dict[str, dict[str, int]]]:
        with self._db.read() as conn:
            q_rows = conn.execute(
                "SELECT query_id, query_text FROM eval_queries WHERE dataset_id = ? ORDER BY query_id ASC",
                (dataset_id,),
            ).fetchall()
            r_rows = conn.execute(
                "SELECT query_id, doc_ref, relevance FROM eval_qrels WHERE dataset_id = ?",
                (dataset_id,),
            ).fetchall()
        queries = [
            {"query_id": str(r["query_id"]), "query_text": str(r["query_text"])} for r in q_rows
        ]
        qrels: dict[str, dict[str, int]] = {}
        for r in r_rows:
            qid = str(r["query_id"])
            qrels.setdefault(qid, {})[str(r["doc_ref"])] = int(r["relevance"])
        return queries, qrels

    def save_run(
        self,
        *,
        dataset_id: str,
        label: str,
        mode: str,
        relevance_mode: str,
        k: int,
        config: dict[str, Any],
        metrics: dict[str, Any],
        perf: dict[str, Any],
        per_query_results: list[dict[str, Any]],
    ) -> dict[str, Any]:
        run_id = str(uuid.uuid4())
        now = _utc_now()
        with self._db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO eval_runs
                  (run_id, dataset_id, label, mode, relevance_mode, k,
                   config_json, metrics_json, perf_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    dataset_id,
                    label,
                    mode,
                    relevance_mode,
                    int(k),
                    json.dumps(config, ensure_ascii=False),
                    json.dumps(metrics, ensure_ascii=False),
                    json.dumps(perf, ensure_ascii=False),
                    now,
                ),
            )
            conn.executemany(
                """
                INSERT INTO eval_results
                  (run_id, query_id, query_text, recall, precision, rr, ndcg, latency_ms, hits_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        run_id,
                        str(r["query_id"]),
                        str(r["query_text"]),
                        float(r["recall"]),
                        float(r["precision"]),
                        float(r["rr"]),
                        float(r["ndcg"]),
                        float(r["latency_ms"]),
                        json.dumps(r.get("hits", []), ensure_ascii=False),
                    )
                    for r in per_query_results
                ],
            )
        saved = self.get_run(run_id)
        assert saved is not None
        return saved

    def list_runs(
        self, *, dataset_id: str | None = None, limit: int = 50
    ) -> list[dict[str, Any]]:
        with self._db.read() as conn:
            if dataset_id:
                rows = conn.execute(
                    """
                    SELECT r.*, d.name AS dataset_name
                    FROM eval_runs r
                    INNER JOIN eval_datasets d ON d.dataset_id = r.dataset_id
                    WHERE r.dataset_id = ?
                    ORDER BY r.created_at DESC
                    LIMIT ?
                    """,
                    (dataset_id, max(1, min(int(limit), 200))),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT r.*, d.name AS dataset_name
                    FROM eval_runs r
                    INNER JOIN eval_datasets d ON d.dataset_id = r.dataset_id
                    ORDER BY r.created_at DESC
                    LIMIT ?
                    """,
                    (max(1, min(int(limit), 200)),),
                ).fetchall()
        return [self._row_to_run(r) for r in rows]

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        with self._db.read() as conn:
            row = conn.execute(
                """
                SELECT r.*, d.name AS dataset_name
                FROM eval_runs r
                INNER JOIN eval_datasets d ON d.dataset_id = r.dataset_id
                WHERE r.run_id = ?
                """,
                (run_id,),
            ).fetchone()
        return self._row_to_run(row) if row is not None else None

    def get_run_results(self, run_id: str) -> list[dict[str, Any]]:
        with self._db.read() as conn:
            rows = conn.execute(
                """
                SELECT query_id, query_text, recall, precision, rr, ndcg, latency_ms, hits_json
                FROM eval_results
                WHERE run_id = ?
                ORDER BY ndcg ASC, query_id ASC
                """,
                (run_id,),
            ).fetchall()
        return [
            {
                "query_id": str(r["query_id"]),
                "query_text": str(r["query_text"]),
                "recall": round(float(r["recall"]), 4),
                "precision": round(float(r["precision"]), 4),
                "rr": round(float(r["rr"]), 4),
                "ndcg": round(float(r["ndcg"]), 4),
                "latency_ms": round(float(r["latency_ms"]), 2),
                "hits": json.loads(r["hits_json"]),
            }
            for r in rows
        ]

    def delete_run(self, run_id: str) -> bool:
        with self._db.transaction() as conn:
            cur = conn.execute("DELETE FROM eval_runs WHERE run_id = ?", (run_id,))
            return cur.rowcount > 0

    @staticmethod
    def _row_to_dataset(row: Any) -> dict[str, Any]:
        return {
            "dataset_id": str(row["dataset_id"]),
            "name": str(row["name"]),
            "source": str(row["source"]),
            "folder_path": row["folder_path"],
            "folder_id": row["folder_id"],
            "query_count": int(row["query_count"]),
            "doc_count": int(row["doc_count"]),
            "run_count": int(row["run_count"]) if "run_count" in row.keys() else 0,
            "metadata": json.loads(row["metadata_json"]),
            "created_at": str(row["created_at"]),
            "updated_at": str(row["updated_at"]),
        }

    @staticmethod
    def _row_to_run(row: Any) -> dict[str, Any]:
        return {
            "run_id": str(row["run_id"]),
            "dataset_id": str(row["dataset_id"]),
            "dataset_name": str(row["dataset_name"]) if "dataset_name" in row.keys() else "",
            "label": str(row["label"]),
            "mode": str(row["mode"]),
            "relevance_mode": str(row["relevance_mode"]),
            "k": int(row["k"]),
            "config": json.loads(row["config_json"]),
            "metrics": json.loads(row["metrics_json"]),
            "perf": json.loads(row["perf_json"]),
            "created_at": str(row["created_at"]),
        }
