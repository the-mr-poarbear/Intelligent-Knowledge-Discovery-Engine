"""Evaluation orchestration: dataset management, MIRACL download, and benchmark runs."""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

from lkde.application.search import RetrievalConfig, SearchService
from lkde.domain.errors import EngineError, ErrorCode
from lkde.domain.models import EnginePaths
from lkde.infrastructure.evaluation.metrics import (
    STRICT_MODE,
    VALID_RELEVANCE_MODES,
    evaluate_query,
    percentile,
)
from lkde.infrastructure.evaluation.miracl_downloader import (
    ExportedBenchmark,
    download_and_export_miracl_fa,
    load_manifest_benchmark,
)
from lkde.infrastructure.memory import get_process_rss_mb
from lkde.infrastructure.paths import directory_size_bytes
from lkde.infrastructure.storage.sqlite.connection import SqliteDatabase
from lkde.infrastructure.storage.sqlite.eval_repository import EvaluationRepository
from lkde.infrastructure.storage.sqlite.repositories import FolderRepository
from lkde.ports.retrieval import RetrievalFilters

logger = logging.getLogger("lkde.eval")

VALID_EVAL_MODES = ("keyword", "dense", "hybrid", "hybrid_rerank")
Notifier = Callable[[str, dict[str, Any]], None]


class EvaluationService:
    def __init__(
        self,
        *,
        db: SqliteDatabase,
        eval_repo: EvaluationRepository,
        folders: FolderRepository,
        search: SearchService,
        paths: EnginePaths,
        notifier: Notifier,
        model_info_fn: Callable[[], dict[str, Any]],
    ) -> None:
        self._db = db
        self._repo = eval_repo
        self._folders = folders
        self._search = search
        self._paths = paths
        self._notifier = notifier
        self._model_info_fn = model_info_fn
        self._download_thread: threading.Thread | None = None
        self._cancel_event = threading.Event()

    def is_downloading(self) -> bool:
        return self._download_thread is not None and self._download_thread.is_alive()

    def list_datasets(self) -> list[dict[str, Any]]:
        datasets = self._repo.list_datasets()
        # Keep folder_id link in sync if user added the benchmark folder in Indexing afterward.
        for ds in datasets:
            if ds.get("folder_path") and not ds.get("folder_id"):
                match = self._folders.get_by_path(str(ds["folder_path"]))
                if match is not None:
                    self._repo.link_dataset_folder(ds["dataset_id"], match.folder_id)
                    ds["folder_id"] = match.folder_id
        return datasets

    def create_custom_dataset(self, name: str) -> dict[str, Any]:
        cleaned = name.strip()
        if not cleaned:
            raise EngineError(ErrorCode.INVALID_PARAMS, "Dataset name must not be empty.")
        return self._repo.upsert_dataset(name=cleaned, source="custom")

    def delete_dataset(self, dataset_id: str) -> bool:
        return self._repo.delete_dataset(dataset_id)

    def get_dataset_details(self, dataset_id: str) -> dict[str, Any]:
        ds = self._repo.get_dataset(dataset_id)
        if ds is None:
            raise EngineError(ErrorCode.VALIDATION_ERROR, f"Dataset not found: {dataset_id}")
        queries, qrels = self._repo.get_queries_and_qrels(dataset_id)
        enriched = []
        for q in queries:
            q_map = qrels.get(q["query_id"], {})
            enriched.append(
                {
                    **q,
                    "positive_count": sum(1 for v in q_map.values() if v >= 2),
                    "related_count": sum(1 for v in q_map.values() if v == 1),
                    "qrels": [
                        {"doc_ref": ref, "relevance": rel}
                        for ref, rel in sorted(q_map.items(), key=lambda kv: (-kv[1], kv[0]))
                    ],
                }
            )
        return {"dataset": ds, "queries": enriched}

    def add_query(
        self,
        *,
        dataset_id: str,
        query_text: str,
        relevant_doc_refs: list[dict[str, Any]],
        query_id: str | None = None,
    ) -> dict[str, Any]:
        if self._repo.get_dataset(dataset_id) is None:
            raise EngineError(ErrorCode.VALIDATION_ERROR, f"Dataset not found: {dataset_id}")
        if not query_text.strip():
            raise EngineError(ErrorCode.INVALID_PARAMS, "Query text must not be empty.")
        return self._repo.add_query_with_qrels(
            dataset_id=dataset_id,
            query_text=query_text,
            relevant_doc_refs=relevant_doc_refs,
            query_id=query_id,
        )

    def delete_query(self, dataset_id: str, query_id: str) -> bool:
        return self._repo.delete_query(dataset_id, query_id)

    def import_exported_folder(
        self, folder_path: str, *, name: str | None = None
    ) -> dict[str, Any]:
        target = Path(folder_path).expanduser().resolve()
        manifest = target / "manifest.json"
        if not manifest.exists():
            raise EngineError(
                ErrorCode.VALIDATION_ERROR,
                f"No manifest.json found in {target}. Download the benchmark into this folder first.",
            )
        exported = load_manifest_benchmark(target)
        return self._register_exported(exported, name=name)

    def _register_exported(
        self, exported: ExportedBenchmark, *, name: str | None = None
    ) -> dict[str, Any]:
        existing = self._repo.get_dataset_by_folder_path(exported.folder_path)
        linked_folder = self._folders.get_by_path(exported.folder_path)
        ds_name = name.strip() if name and name.strip() else f"MIRACL-fa ({exported.query_count} queries)"
        return self._repo.upsert_dataset(
            dataset_id=existing["dataset_id"] if existing else None,
            name=ds_name,
            source="miracl-fa",
            folder_path=exported.folder_path,
            folder_id=linked_folder.folder_id if linked_folder else None,
            metadata={
                "split": "dev",
                "format_counts": exported.format_counts,
                "pdf_backend": exported.pdf_backend,
                "manifest_path": exported.manifest_path,
            },
            queries=exported.queries,
            qrels=exported.qrels,
        )

    def start_miracl_download(
        self,
        *,
        folder_path: str,
        max_queries: int = 50,
        name: str | None = None,
    ) -> dict[str, Any]:
        if self.is_downloading():
            raise EngineError(
                ErrorCode.JOB_CONFLICT, "A benchmark download is already in progress."
            )
        target = Path(folder_path).expanduser().resolve()
        clamped_queries = max(5, min(int(max_queries), 200))
        self._cancel_event.clear()

        def _worker() -> None:
            try:
                exported = download_and_export_miracl_fa(
                    target,
                    max_queries=clamped_queries,
                    cancel_event=self._cancel_event,
                    on_progress=lambda payload: self._notifier("eval.download_progress", payload),
                )
                dataset = self._register_exported(exported, name=name)
                self._notifier(
                    "eval.download_progress",
                    {
                        "state": "ready",
                        "percent": 100.0,
                        "dataset": dataset,
                        "format_counts": exported.format_counts,
                        "pdf_backend": exported.pdf_backend,
                        "message": f"Benchmark ready ({exported.doc_count} mixed-format docs, {exported.query_count} queries).",
                    },
                )
            except InterruptedError:
                self._notifier(
                    "eval.download_progress",
                    {
                        "state": "cancelled",
                        "message": "Benchmark download cancelled.",
                    },
                )
            except Exception as exc:
                logger.exception("MIRACL-fa benchmark download failed")
                self._notifier(
                    "eval.download_progress",
                    {
                        "state": "error",
                        "message": f"Download failed: {exc}",
                    },
                )

        self._download_thread = threading.Thread(
            target=_worker, name="lkde-eval-download", daemon=True
        )
        self._download_thread.start()
        return {
            "started": True,
            "folder_path": str(target),
            "max_queries": clamped_queries,
        }

    def cancel_download(self) -> bool:
        if not self.is_downloading():
            return False
        self._cancel_event.set()
        return True

    def _latest_indexing_throughput(self, folder_id: str | None) -> float | None:
        with self._db.read() as conn:
            if folder_id:
                row = conn.execute(
                    """
                    SELECT succeeded_items, started_at, finished_at
                    FROM indexing_jobs
                    WHERE status = 'completed' AND folder_id = ? AND succeeded_items > 0
                    ORDER BY finished_at DESC LIMIT 1
                    """,
                    (folder_id,),
                ).fetchone()
            else:
                row = None
            if row is None:
                row = conn.execute(
                    """
                    SELECT succeeded_items, started_at, finished_at
                    FROM indexing_jobs
                    WHERE status = 'completed' AND succeeded_items > 0
                    ORDER BY finished_at DESC LIMIT 1
                    """
                ).fetchone()
        if row is None or not row["started_at"] or not row["finished_at"]:
            return None
        from datetime import datetime

        try:
            t0 = datetime.fromisoformat(str(row["started_at"]))
            t1 = datetime.fromisoformat(str(row["finished_at"]))
            minutes = max((t1 - t0).total_seconds() / 60.0, 1e-6)
            return round(int(row["succeeded_items"]) / minutes, 1)
        except ValueError:
            return None

    def run_comparison(
        self,
        *,
        dataset_id: str,
        modes: list[str] | None = None,
        k: int = 10,
        relevance_mode: str = STRICT_MODE,
        short_chunk_penalty_enabled: bool | None = None,
        label_prefix: str | None = None,
    ) -> list[dict[str, Any]]:
        ds = self._repo.get_dataset(dataset_id)
        if ds is None:
            raise EngineError(ErrorCode.VALIDATION_ERROR, f"Dataset not found: {dataset_id}")
        queries, qrels_map = self._repo.get_queries_and_qrels(dataset_id)
        if not queries:
            raise EngineError(
                ErrorCode.VALIDATION_ERROR, "Dataset has no queries to evaluate."
            )

        eff_k = max(1, min(int(k), 50))
        eff_rel_mode = relevance_mode if relevance_mode in VALID_RELEVANCE_MODES else STRICT_MODE
        selected_modes = [
            m for m in (modes or ["keyword", "dense", "hybrid"]) if m in VALID_EVAL_MODES
        ]
        if not selected_modes:
            selected_modes = ["hybrid"]

        # Resolve linked folder so benchmark searches aren't diluted by unrelated personal files.
        folder_id = ds.get("folder_id")
        if ds.get("folder_path") and not folder_id:
            folder_obj = self._folders.get_by_path(str(ds["folder_path"]))
            if folder_obj is not None:
                folder_id = folder_obj.folder_id
                self._repo.link_dataset_folder(dataset_id, folder_id)

        filters = RetrievalFilters(folder_ids=(str(folder_id),) if folder_id else ())
        folder_chunk_opts: dict[str, Any] = {}
        if folder_id:
            fo = self._folders.get_folder(str(folder_id))
            if fo is not None:
                folder_chunk_opts = {
                    "chunk_size": fo.options.chunk_size,
                    "chunk_overlap": fo.options.chunk_overlap,
                }

        # Check which doc_refs actually exist as indexed documents right now.
        with self._db.read() as conn:
            if folder_id:
                rows = conn.execute(
                    "SELECT document_id, filename FROM documents WHERE deleted_at IS NULL AND status = 'indexed' AND folder_id = ?",
                    (str(folder_id),),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT document_id, filename FROM documents WHERE deleted_at IS NULL AND status = 'indexed'"
                ).fetchall()
        indexed_filenames = {str(r["filename"]) for r in rows}
        indexed_doc_ids = {str(r["document_id"]) for r in rows}
        indexed_all_refs = indexed_filenames | indexed_doc_ids

        original_cfg = self._search.get_config()
        eff_penalty = (
            original_cfg.short_chunk_penalty_enabled
            if short_chunk_penalty_enabled is None
            else bool(short_chunk_penalty_enabled)
        )
        temp_cfg = RetrievalConfig.from_dict(
            {**original_cfg.to_dict(), "short_chunk_penalty_enabled": eff_penalty}
        )

        model_info = self._model_info_fn()
        sqlite_bytes = directory_size_bytes(self._paths.db_dir)
        qdrant_bytes = directory_size_bytes(self._paths.qdrant_dir)
        docs_per_min = self._latest_indexing_throughput(str(folder_id) if folder_id else None)

        runs_created: list[dict[str, Any]] = []
        try:
            self._search.set_config(temp_cfg)
            for eval_mode in selected_modes:
                search_mode = "hybrid" if eval_mode == "hybrid_rerank" else eval_mode
                use_reranker = eval_mode == "hybrid_rerank"

                per_query: list[dict[str, Any]] = []
                latencies: list[float] = []
                embed_times: list[float] = []
                recalls: list[float] = []
                precisions: list[float] = []
                rrs: list[float] = []
                ndcgs: list[float] = []
                skipped = 0
                missing_docs_seen: set[str] = set()
                warnings_seen: set[str] = set()

                for q in queries:
                    qid = q["query_id"]
                    qtext = q["query_text"]
                    raw_qrels = qrels_map.get(qid, {})
                    for ref, rel in raw_qrels.items():
                        if rel >= 2 and ref not in indexed_all_refs:
                            missing_docs_seen.add(ref)

                    # Over-fetch chunks so deduplication yields up to K unique documents.
                    res = self._search.search(
                        qtext,
                        mode=search_mode,
                        use_reranker=use_reranker,
                        limit=min(100, max(eff_k * 4, 40)),
                        filters=filters,
                    )
                    for w in res.get("warnings", []):
                        warnings_seen.add(str(w))

                    # Deduplicate ranked hits by doc_ref (prefer filename if qrels use filenames).
                    seen_refs: set[str] = set()
                    ranked_refs: list[str] = []
                    hits_summary: list[dict[str, Any]] = []
                    for hit in res["results"]:
                        doc_ref = (
                            str(hit["filename"])
                            if hit["filename"] in raw_qrels or ds["source"] == "miracl-fa"
                            else str(hit["document_id"])
                        )
                        if doc_ref in seen_refs:
                            continue
                        seen_refs.add(doc_ref)
                        ranked_refs.append(doc_ref)
                        hits_summary.append(
                            {
                                "doc_ref": doc_ref,
                                "score": hit["score"],
                                "rel": raw_qrels.get(doc_ref, 0),
                            }
                        )
                        if len(ranked_refs) >= eff_k:
                            break

                    qm = evaluate_query(
                        ranked_refs, raw_qrels, k=eff_k, relevance_mode=eff_rel_mode
                    )
                    if qm is None:
                        skipped += 1
                        continue

                    lat = float(res["latency_ms"]["total"])
                    emb = float(res["latency_ms"]["embed"])
                    latencies.append(lat)
                    if emb > 0:
                        embed_times.append(emb)
                    recalls.append(qm.recall)
                    precisions.append(qm.precision)
                    rrs.append(qm.rr)
                    ndcgs.append(qm.ndcg)
                    per_query.append(
                        {
                            "query_id": qid,
                            "query_text": qtext,
                            "recall": qm.recall,
                            "precision": qm.precision,
                            "rr": qm.rr,
                            "ndcg": qm.ndcg,
                            "latency_ms": lat,
                            "hits": hits_summary,
                        }
                    )

                n = len(per_query)
                metrics = {
                    "recall_at_k": round(sum(recalls) / n, 4) if n else 0.0,
                    "precision_at_k": round(sum(precisions) / n, 4) if n else 0.0,
                    "mrr": round(sum(rrs) / n, 4) if n else 0.0,
                    "ndcg_at_k": round(sum(ndcgs) / n, 4) if n else 0.0,
                    "evaluated_queries": n,
                    "skipped_queries": skipped,
                    "missing_docs": len(missing_docs_seen),
                    "warnings": sorted(warnings_seen),
                }
                perf = {
                    "latency_p50_ms": round(percentile(latencies, 50), 2),
                    "latency_p95_ms": round(percentile(latencies, 95), 2),
                    "latency_avg_ms": round(sum(latencies) / len(latencies), 2) if latencies else 0.0,
                    "embed_avg_ms": round(sum(embed_times) / len(embed_times), 2) if embed_times else 0.0,
                    "memory_mb": get_process_rss_mb(),
                    "sqlite_bytes": sqlite_bytes,
                    "qdrant_bytes": qdrant_bytes,
                    "indexing_docs_per_min": docs_per_min,
                }
                cfg_snapshot = {
                    **temp_cfg.to_dict(),
                    "use_reranker": use_reranker,
                    "embedding_profile": model_info.get("profile_id"),
                    "model_id": model_info.get("model_id"),
                    **folder_chunk_opts,
                }
                suffix = " + LP" if eff_penalty else " (no LP)"
                base_label = {
                    "keyword": "BM25",
                    "dense": "Dense",
                    "hybrid": "Hybrid RRF",
                    "hybrid_rerank": "Hybrid + Rerank",
                }[eval_mode]
                label = f"{label_prefix.strip()} · {base_label}{suffix}" if label_prefix and label_prefix.strip() else f"{base_label}{suffix}"
                saved = self._repo.save_run(
                    dataset_id=dataset_id,
                    label=label,
                    mode=eval_mode,
                    relevance_mode=eff_rel_mode,
                    k=eff_k,
                    config=cfg_snapshot,
                    metrics=metrics,
                    perf=perf,
                    per_query_results=per_query,
                )
                runs_created.append(saved)
        finally:
            self._search.set_config(original_cfg)

        return runs_created

    def list_runs(self, *, dataset_id: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
        return self._repo.list_runs(dataset_id=dataset_id, limit=limit)

    def get_run_details(self, run_id: str) -> dict[str, Any]:
        run = self._repo.get_run(run_id)
        if run is None:
            raise EngineError(ErrorCode.VALIDATION_ERROR, f"Evaluation run not found: {run_id}")
        return {"run": run, "results": self._repo.get_run_results(run_id)}

    def delete_run(self, run_id: str) -> bool:
        return self._repo.delete_run(run_id)
