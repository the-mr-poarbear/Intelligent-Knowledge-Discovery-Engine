"""Integration and unit tests for Phase 4 search pipeline."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path

from lkde.application.indexing import IndexingOrchestrator
from lkde.application.search import RetrievalConfig, SearchService, compute_length_penalty
from lkde.infrastructure.chunking.recursive import RecursiveStructureChunker
from lkde.infrastructure.parsers.registry import build_default_parser_registry
from lkde.infrastructure.retrieval.bm25 import Bm25KeywordRetriever, build_safe_fts_query
from lkde.infrastructure.retrieval.dense import DenseRetriever
from lkde.infrastructure.retrieval.formatter import ResultFormatter, build_snippet
from lkde.infrastructure.retrieval.query_embedder import QueryEmbedder
from lkde.infrastructure.retrieval.rrf import ReciprocalRankFusion
from lkde.infrastructure.storage.qdrant.store import (
    QdrantLocalVectorStore,
    collection_name_for_profile,
)
from lkde.infrastructure.storage.sqlite.connection import SqliteDatabase
from lkde.infrastructure.storage.sqlite.migrations import apply_migrations
from lkde.infrastructure.storage.sqlite.repositories import (
    DocumentRepository,
    EventRepository,
    FolderRepository,
    JobRepository,
)
from lkde.ports.retrieval import CandidateHit, RetrievalFilters
from lkde.ports.vector_store import VectorPoint


class ToySemanticEmbedder:
    """Tiny 3-d deterministic embedder separating battery vs cooking vs software topics."""

    @property
    def profile_id(self) -> str:
        return "toy:3:v1"

    @property
    def model_id(self) -> str:
        return "toy/embed"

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
            1.0 if any(w in low for w in ("battery", "thermal", "lithium", "باتری", "حرارتی")) else 0.05,
            1.0 if any(w in low for w in ("bread", "sourdough", "bake", "نان")) else 0.05,
            1.0 if any(w in low for w in ("sqlite", "qdrant", "fts5", "index")) else 0.05,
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


class FakeReranker:
    @property
    def name(self) -> str:
        return "fake-reranker"

    def is_available(self) -> bool:
        return True

    def rerank(
        self,
        query: str,
        candidates: list[tuple[CandidateHit, str]],
        *,
        limit: int,
    ) -> list[CandidateHit]:
        del query
        # Reverse order to prove reranker truly controls final ranking.
        reversed_items = list(reversed(candidates))[:limit]
        return [
            CandidateHit(
                chunk_id=hit.chunk_id,
                document_id=hit.document_id,
                score=round(1.0 - idx * 0.1, 3),
                rank=idx + 1,
                retriever=hit.retriever,
                breakdown={**hit.breakdown, "reranker": {"score": round(1.0 - idx * 0.1, 3)}},
            )
            for idx, (hit, _) in enumerate(reversed_items)
        ]


def test_build_safe_fts_query_escapes_special_syntax() -> None:
    expr = build_safe_fts_query('ISO-26262 AND "thermal" NOT كتاب')
    assert "OR" in expr
    assert '"ISO"*' in expr
    assert '"26262"*' in expr
    assert '"کتاب"*' in expr  # Arabic Kaf -> Persian Kaf normalized


def test_rrf_fusion_merges_multiple_retrievers() -> None:
    rrf = ReciprocalRankFusion(k=60)
    fused = rrf.fuse(
        {
            "dense": [
                CandidateHit("c1", "d1", 0.9, 1, "dense"),
                CandidateHit("c2", "d2", 0.8, 2, "dense"),
            ],
            "keyword": [
                CandidateHit("c2", "d2", 5.0, 1, "keyword"),
                CandidateHit("c3", "d3", 2.0, 2, "keyword"),
            ],
            "graph": [
                CandidateHit("c2", "d2", 1.0, 1, "graph"),
            ],
        },
        limit=3,
    )
    assert fused[0].chunk_id == "c2"  # agreed upon by all 3 retrievers
    assert set(fused[0].breakdown.keys()) == {"dense", "keyword", "graph"}
    assert len(fused) == 3


def test_build_snippet_centers_around_match() -> None:
    text = ("intro words " * 25) + "CRITICAL runaway separator failure " + ("trailing " * 25)
    snip = build_snippet(text, "runaway", max_len=120)
    assert "runaway" in snip
    assert len(snip) <= 130


def test_hybrid_dense_keyword_filters_rerank_and_stale_vector_guard(tmp_path: Path) -> None:
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    (docs_dir / "battery.md").write_text(
        "# Cooling\n\nLithium battery thermal runaway prevention guide.\n", encoding="utf-8"
    )
    (docs_dir / "persian.txt").write_text("مدیریت حرارتی باتری لیتیوم یونی\n", encoding="utf-8")
    (docs_dir / "bread.txt").write_text("How to bake crusty sourdough bread at home.\n", encoding="utf-8")

    db = SqliteDatabase(tmp_path / "db" / "lkde.sqlite")
    apply_migrations(db)
    folders = FolderRepository(db)
    docs = DocumentRepository(db)
    jobs = JobRepository(db)
    events = EventRepository(db)
    vectors = QdrantLocalVectorStore(tmp_path / "qdrant")
    embedder = ToySemanticEmbedder()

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
        config=RetrievalConfig(default_mode="hybrid", rrf_k=60),
    )

    try:
        folders.add_folder(str(docs_dir))
        indexer.start()
        indexer.wait_for_idle(timeout=10.0)

        # Inject a stale orphan vector into Qdrant — must NEVER leak into results!
        col = collection_name_for_profile(embedder.profile_id)
        vectors.upsert(
            col,
            [
                VectorPoint(
                    point_id="00000000-0000-0000-0000-00000000dead",
                    vector=[1.0, 0.0, 0.0],
                    payload={"document_id": "stale-doc", "version": 1, "folder_id": "x", "file_ext": ".txt", "modified_at_ts": 1},
                )
            ],
        )

        # 1. Hybrid search finds both English + Persian battery docs and skips stale vector
        res = search.search("battery thermal", mode="hybrid", limit=10)
        filenames = [r["filename"] for r in res["results"]]
        assert "battery.md" in filenames
        assert "persian.txt" in filenames
        assert all(r["document_id"] != "stale-doc" for r in res["results"])
        assert res["results"][0]["filename"] == "battery.md"
        assert res["latency_ms"]["total"] >= 0

        # 2. Keyword (BM25) search with file_ext filter
        kw_res = search.search(
            "runaway",
            mode="keyword",
            filters=RetrievalFilters(file_exts=(".md",)),
        )
        assert [r["filename"] for r in kw_res["results"]] == ["battery.md"]

        # 3. Reranker unavailable degrades gracefully with warning
        no_rr = search.search("battery", mode="hybrid", use_reranker=True)
        assert no_rr["reranked"] is False
        assert no_rr["warnings"]

        # 4. Reranker enabled re-orders candidates cleanly
        search.set_reranker(FakeReranker())
        rr_res = search.search("battery", mode="hybrid", use_reranker=True, limit=2)
        assert rr_res["reranked"] is True
        assert len(rr_res["results"]) == 2
        assert "reranker" in rr_res["results"][0]["breakdown"]

        # 5. Facets reflect real SQLite docs
        facets = search.get_facets()
        assert len(facets["folders"]) == 1
        assert facets["folders"][0]["doc_count"] == 3
        assert {e["file_ext"] for e in facets["file_exts"]} == {".md", ".txt"}

        # 6. Filename matches strip finds matching files (even empty_text/scanned PDFs)
        scanned = docs_dir / "card_melli.txt"
        scanned.write_text("", encoding="utf-8")
        indexer.start()
        indexer.wait_for_idle(timeout=10.0)
        fm_res = search.search("card melli", mode="keyword")
        assert any(f["filename"] == "card_melli.txt" for f in fm_res["filename_matches"])
        assert fm_res["filename_matches"][0]["status"] == "empty_text"
    finally:
        indexer.shutdown()
        vectors.close()
        db.close()


def test_compute_length_penalty_curve() -> None:
    assert compute_length_penalty(120, min_chars=120, floor=0.45, alpha=0.6) == 1.0
    assert compute_length_penalty(400, min_chars=120, floor=0.45, alpha=0.6) == 1.0
    mid = compute_length_penalty(60, min_chars=120, floor=0.45, alpha=0.6)
    assert 0.6 < mid < 0.7
    assert compute_length_penalty(5, min_chars=120, floor=0.45, alpha=0.6) == 0.45


def test_short_chunk_penalty_demotes_tiny_fragments(tmp_path: Path) -> None:
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    (docs_dir / "short_frag.txt").write_text("quantum annealing", encoding="utf-8")
    (docs_dir / "rich_doc.txt").write_text(
        "Quantum annealing is an optimization metaheuristic used to solve combinatorial "
        "problems by finding the global minimum of an objective function over discrete "
        "candidate states using controlled quantum fluctuations across energy barriers.",
        encoding="utf-8",
    )

    db = SqliteDatabase(tmp_path / "db" / "lkde.sqlite")
    apply_migrations(db)
    folders = FolderRepository(db)
    docs = DocumentRepository(db)
    jobs = JobRepository(db)
    events = EventRepository(db)
    vectors = QdrantLocalVectorStore(tmp_path / "qdrant")
    embedder = ToySemanticEmbedder()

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
        config=RetrievalConfig(
            default_mode="keyword",
            short_chunk_penalty_enabled=True,
            short_chunk_min_chars=120,
            short_chunk_penalty_floor=0.45,
            short_chunk_penalty_alpha=0.6,
        ),
    )

    try:
        folders.add_folder(str(docs_dir))
        indexer.start()
        indexer.wait_for_idle(timeout=10.0)

        penalized = search.search("quantum annealing", mode="keyword", limit=5)
        assert [r["filename"] for r in penalized["results"]] == ["rich_doc.txt", "short_frag.txt"]
        assert "length_penalty" in penalized["results"][1]["breakdown"]
        assert penalized["results"][1]["breakdown"]["length_penalty"]["factor"] < 0.6

        # With penalty disabled, the short exact-match chunk jumps back above the longer doc.
        search.set_config(RetrievalConfig(default_mode="keyword", short_chunk_penalty_enabled=False))
        raw = search.search("quantum annealing", mode="keyword", limit=5)
        assert [r["filename"] for r in raw["results"]] == ["short_frag.txt", "rich_doc.txt"]
        assert "length_penalty" not in raw["results"][0]["breakdown"]
    finally:
        indexer.shutdown()
        vectors.close()
        db.close()
