"""Unit and integration tests for Phase 6 evaluation metrics, exporter, and service."""

from __future__ import annotations

import json
import math
from pathlib import Path

from lkde.application.evaluation import EvaluationService
from lkde.application.indexing import IndexingOrchestrator
from lkde.application.search import RetrievalConfig, SearchService
from lkde.infrastructure.paths import resolve_engine_paths
from lkde.infrastructure.chunking.recursive import RecursiveStructureChunker
from lkde.infrastructure.evaluation.metrics import (
    DISCOVERY_MODE,
    STRICT_MODE,
    evaluate_query,
    percentile,
)
from lkde.infrastructure.evaluation.miracl_downloader import (
    _export_pdfs_batch,
    _parse_topics_and_qrels,
    _write_docx_rtl,
    assign_format_for_docid,
)
from lkde.infrastructure.parsers.pdf_parser import PdfParser
from lkde.infrastructure.parsers.registry import build_default_parser_registry
from lkde.infrastructure.retrieval.bm25 import Bm25KeywordRetriever
from lkde.infrastructure.retrieval.dense import DenseRetriever
from lkde.infrastructure.retrieval.formatter import ResultFormatter
from lkde.infrastructure.retrieval.query_embedder import QueryEmbedder
from lkde.infrastructure.storage.qdrant.store import QdrantLocalVectorStore
from lkde.infrastructure.storage.sqlite.connection import SqliteDatabase
from lkde.infrastructure.storage.sqlite.eval_repository import EvaluationRepository
from lkde.infrastructure.storage.sqlite.migrations import apply_migrations
from lkde.infrastructure.storage.sqlite.repositories import (
    DocumentRepository,
    EventRepository,
    FolderRepository,
    JobRepository,
)


class ToyEvalEmbedder:
    @property
    def profile_id(self) -> str:
        return "toy-eval:3:v1"

    @property
    def model_id(self) -> str:
        return "toy/eval"

    @property
    def dimension(self) -> int:
        return 3

    @property
    def is_loaded(self) -> bool:
        return True

    @property
    def device(self) -> str:
        return "cpu"

    def is_available(self) -> bool:
        return True

    def _vec(self, text: str) -> list[float]:
        low = text.lower()
        scores = [
            1.0 if any(w in low for w in ("battery", "cooling", "thermal", "باتری", "حرارتی")) else 0.05,
            1.0 if any(w in low for w in ("solar", "panel", "inverter", "خورشیدی")) else 0.05,
            1.0 if any(w in low for w in ("bread", "bake", "flour", "نان")) else 0.05,
        ]
        norm = math.sqrt(sum(x * x for x in scores)) or 1.0
        return [x / norm for x in scores]

    def embed_documents(self, texts: list[str], *, batch_size: int = 16) -> list[list[float]]:
        del batch_size
        return [self._vec(t) for t in texts]

    def embed_query(self, query: str) -> list[float]:
        return self._vec(query)

    def unload(self) -> None:
        pass


def test_metrics_strict_vs_discovery_graded() -> None:
    qrels = {"exact.pdf": 2, "related.txt": 1, "other.md": 0}
    ranked = ["related.txt", "exact.pdf", "noise.txt"]

    strict = evaluate_query(ranked, qrels, k=3, relevance_mode=STRICT_MODE)
    assert strict is not None
    assert strict.recall == 1.0
    assert abs(strict.precision - (1.0 / 3.0)) < 1e-6
    assert abs(strict.rr - 0.5) < 1e-6  # exact.pdf is rank #2
    assert 0.6 < strict.ndcg < 0.7

    discovery = evaluate_query(ranked, qrels, k=3, relevance_mode=DISCOVERY_MODE)
    assert discovery is not None
    assert discovery.recall == 1.0  # both related + exact hit
    assert abs(discovery.precision - (2.0 / 3.0)) < 1e-6
    assert discovery.rr == 1.0  # related.txt hits at rank #1
    # Exact doc at rank #2 instead of rank #1 MUST still score < 1.0 NDCG!
    assert 0.7 < discovery.ndcg < 1.0


def test_percentile_interpolation() -> None:
    assert percentile([], 50) == 0.0
    assert percentile([10.0], 95) == 10.0
    assert percentile([10.0, 20.0, 30.0, 40.0], 50) == 25.0
    assert abs(percentile([10.0, 20.0, 30.0, 40.0], 95) - 38.5) < 1e-6


def test_deterministic_format_assignment_and_tsv_parsing() -> None:
    sample_ids = [f"{i}#0" for i in range(500)]
    first = [assign_format_for_docid(d) for d in sample_ids]
    second = [assign_format_for_docid(d) for d in sample_ids]
    assert first == second
    assert set(first) == {".txt", ".md", ".docx", ".pdf"}

    topics = "q2\tsecond question\nq1\tfirst question\n"
    qrels = (
        "q2\tQ0\t20#0\t1\n"
        "q2\tQ0\t21#0\t0\n"
        "q1\tQ0\t10#0\t1\n"
        "q1\tQ0\t11#0\t0\n"
    )
    queries, parsed_qrels, needed = _parse_topics_and_qrels(topics, qrels, max_queries=1)
    assert [q["query_id"] for q in queries] == ["q1"]  # sorted deterministically
    assert needed == {"10#0", "11#0"}
    rel_values = sorted(r["relevance"] for r in parsed_qrels)
    assert rel_values == [1, 2]


def test_evaluation_service_mixed_formats_and_persistence(tmp_path: Path) -> None:
    bench_dir = tmp_path / "miracl_bench"
    bench_dir.mkdir()
    (bench_dir / "doc_pos.txt").write_text(
        "Battery thermal runaway cooling systems prevent overheating in lithium packs.",
        encoding="utf-8",
    )
    (bench_dir / "doc_rel.md").write_text(
        "# Battery History\n\nBattery cells were improved significantly during the 1990s for laptops.",
        encoding="utf-8",
    )
    _write_docx_rtl(
        bench_dir / "doc_solar.docx",
        "Solar Energy",
        "Solar panel inverters convert direct current into alternating current.",
    )
    _export_pdfs_batch(
        [
            (
                bench_dir / "doc_fa.pdf",
                "سیستم خنک کننده",
                "سیستم مدیریت حرارتی باتری باعث افزایش ایمنی و طول عمر سلول‌ها می‌شود.",
            )
        ]
    )

    manifest = {
        "source": "miracl-fa",
        "split": "dev",
        "format_counts": {".txt": 1, ".md": 1, ".docx": 1, ".pdf": 1},
        "pdf_backend": "test",
        "docs": {
            "1#0": {"filename": "doc_pos.txt", "ext": ".txt"},
            "2#0": {"filename": "doc_rel.md", "ext": ".md"},
            "3#0": {"filename": "doc_solar.docx", "ext": ".docx"},
            "4#0": {"filename": "doc_fa.pdf", "ext": ".pdf"},
        },
        "queries": [
            {"query_id": "q1", "query_text": "battery thermal runaway cooling"},
            {"query_id": "q2", "query_text": "solar panel inverter"},
        ],
        "qrels": [
            {"query_id": "q1", "doc_ref": "doc_pos.txt", "relevance": 2},
            {"query_id": "q1", "doc_ref": "doc_rel.md", "relevance": 1},
            {"query_id": "q2", "doc_ref": "doc_solar.docx", "relevance": 2},
        ],
    }
    (bench_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False), encoding="utf-8"
    )

    # Sanity-check our generated Persian PDF is readable by PdfParser.
    segs = list(PdfParser().iter_segments(bench_dir / "doc_fa.pdf"))
    assert segs and any("باتری" in s.text or "حرارتی" in s.text for s in segs)

    root = tmp_path / "data"
    paths = resolve_engine_paths(str(root))
    paths.ensure_exists()

    db = SqliteDatabase(paths.sqlite_path)
    assert apply_migrations(db) == 2
    folders = FolderRepository(db)
    docs = DocumentRepository(db)
    jobs = JobRepository(db)
    events = EventRepository(db)
    eval_repo = EvaluationRepository(db)
    vectors = QdrantLocalVectorStore(paths.qdrant_dir)
    embedder = ToyEvalEmbedder()

    indexer = IndexingOrchestrator(
        folders=folders,
        documents=docs,
        jobs=jobs,
        events=events,
        parser_registry=build_default_parser_registry(),
        chunker=RecursiveStructureChunker(),
        notifier=lambda _m, _p: None,
        embedding_provider=embedder,
        vector_store=vectors,
    )
    search = SearchService(
        db=db,
        query_embedder=QueryEmbedder(embedder),
        dense_retriever=DenseRetriever(vectors, embedder.profile_id),
        keyword_retriever=Bm25KeywordRetriever(db),
        formatter=ResultFormatter(db),
        config=RetrievalConfig(default_mode="hybrid", short_chunk_penalty_enabled=True),
    )
    eval_svc = EvaluationService(
        db=db,
        eval_repo=eval_repo,
        folders=folders,
        search=search,
        paths=paths,
        notifier=lambda _m, _p: None,
        model_info_fn=lambda: {"profile_id": embedder.profile_id, "model_id": embedder.model_id},
    )

    try:
        folders.add_folder(str(bench_dir))
        indexer.start()
        indexer.wait_for_idle(timeout=15.0)

        ds = eval_svc.import_exported_folder(str(bench_dir))
        assert ds["query_count"] == 2
        assert ds["folder_id"] is not None

        strict_runs = eval_svc.run_comparison(
            dataset_id=ds["dataset_id"],
            modes=["keyword", "dense", "hybrid"],
            k=5,
            relevance_mode="strict",
            short_chunk_penalty_enabled=False,
        )
        assert len(strict_runs) == 3
        # Persisted RetrievalConfig must NOT be mutated by temporary eval override.
        assert search.get_config().short_chunk_penalty_enabled is True
        by_mode = {r["mode"]: r for r in strict_runs}
        assert by_mode["keyword"]["metrics"]["recall_at_k"] == 1.0
        assert by_mode["hybrid"]["metrics"]["mrr"] >= 0.5

        disc_runs = eval_svc.run_comparison(
            dataset_id=ds["dataset_id"],
            modes=["keyword"],
            k=5,
            relevance_mode="discovery",
        )
        assert disc_runs[0]["relevance_mode"] == "discovery"
        details = eval_svc.get_run_details(disc_runs[0]["run_id"])
        assert len(details["results"]) == 2

        # Custom dataset query add/delete
        custom = eval_svc.create_custom_dataset("My Notes")
        added = eval_svc.add_query(
            dataset_id=custom["dataset_id"],
            query_text="solar converter",
            relevant_doc_refs=[{"doc_ref": "doc_solar.docx", "relevance": 2}],
        )
        assert eval_svc.get_dataset_details(custom["dataset_id"])["dataset"]["query_count"] == 1
        assert eval_svc.delete_query(custom["dataset_id"], added["query_id"]) is True
        assert eval_svc.delete_dataset(custom["dataset_id"]) is True
    finally:
        indexer.shutdown()
        vectors.close()
        db.close()
