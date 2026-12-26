"""Tests for Qdrant local vector persistence, embedding integration, and rebuild."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path

from lkde.application.indexing import IndexingOrchestrator
from lkde.domain.models import JobStatus, JobType
from lkde.infrastructure.chunking.recursive import RecursiveStructureChunker
from lkde.infrastructure.embeddings.bge_m3 import is_valid_local_model_dir
from lkde.infrastructure.parsers.registry import build_default_parser_registry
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
from lkde.ports.vector_store import VectorPoint


class FakeEmbeddingProvider:
    """Deterministic unit-norm 8-d embedding provider for testing real Qdrant wiring."""

    def __init__(self, available: bool = True) -> None:
        self._available = available

    @property
    def profile_id(self) -> str:
        return "fake-emb:8:v1"

    @property
    def model_id(self) -> str:
        return "fake/model"

    @property
    def dimension(self) -> int:
        return 8

    @property
    def is_loaded(self) -> bool:
        return self._available

    @property
    def device(self) -> str:
        return "cpu"

    def is_available(self) -> bool:
        return self._available

    def _vec(self, text: str) -> list[float]:
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        raw = [((b / 127.5) - 1.0) for b in digest[:8]]
        norm = math.sqrt(sum(x * x for x in raw)) or 1.0
        return [x / norm for x in raw]

    def embed_documents(self, texts: list[str], *, batch_size: int = 16) -> list[list[float]]:
        assert batch_size >= 1
        return [self._vec(t) for t in texts]

    def embed_query(self, query: str) -> list[float]:
        return self._vec(query)

    def unload(self) -> None:
        pass


def test_qdrant_local_persistence_and_filters(tmp_path: Path) -> None:
    qdir = tmp_path / "qdrant"
    col = collection_name_for_profile("bge-m3:1024:v1")
    assert col == "chunks__bge_m3__1024__v1"

    store = QdrantLocalVectorStore(qdir)
    store.ensure_collection("test_col", 4)
    store.upsert(
        "test_col",
        [
            VectorPoint(
                point_id="00000000-0000-0000-0000-000000000001",
                vector=[1.0, 0.0, 0.0, 0.0],
                payload={"document_id": "d1", "version": 1, "folder_id": "f1", "file_ext": ".pdf", "modified_at_ts": 100},
            ),
            VectorPoint(
                point_id="00000000-0000-0000-0000-000000000002",
                vector=[0.9, 0.1, 0.0, 0.0],
                payload={"document_id": "d2", "version": 1, "folder_id": "f2", "file_ext": ".md", "modified_at_ts": 200},
            ),
        ],
    )
    assert store.count("test_col") == 2

    hits = store.search("test_col", [1.0, 0.0, 0.0, 0.0], limit=5, filters={"folder_ids": ["f2"]})
    assert len(hits) == 1
    assert hits[0].payload["document_id"] == "d2"
    store.close()

    # Reopen from disk to prove persistence works across restarts.
    reopened = QdrantLocalVectorStore(qdir)
    try:
        assert reopened.count("test_col") == 2
        reopened.delete_folder("test_col", "f1")
        assert reopened.count("test_col") == 1
    finally:
        reopened.close()


def test_indexing_embeddings_version_swap_delete_and_rebuild(tmp_path: Path) -> None:
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    doc_file = docs_dir / "battery.txt"
    doc_file.write_text("Thermal runaway prevention in lithium cells.", encoding="utf-8")

    db = SqliteDatabase(tmp_path / "db" / "lkde.sqlite")
    apply_migrations(db)
    folders = FolderRepository(db)
    docs = DocumentRepository(db)
    jobs = JobRepository(db)
    events = EventRepository(db)
    vectors = QdrantLocalVectorStore(tmp_path / "qdrant")
    embedder = FakeEmbeddingProvider(available=False)
    col = collection_name_for_profile(embedder.profile_id)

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
    try:
        folder = folders.add_folder(str(docs_dir))

        # 1. Model unavailable: SQLite + FTS5 still index cleanly, Qdrant stays empty.
        indexer.start(job_type=JobType.INCREMENTAL)
        indexer.wait_for_idle(timeout=10.0)
        assert vectors.count(col) == 0
        assert docs.get_aggregate_stats()["indexed_documents"] == 1
        assert docs.get_aggregate_stats()["embedded_documents"] == 0

        # 2. Model becomes available -> rebuild_vector_index embeds directly from SQLite.
        embedder._available = True
        indexer.rebuild_vector_index()
        indexer.wait_for_idle(timeout=10.0)
        assert indexer.get_status()["status"] == str(JobStatus.COMPLETED)
        assert vectors.count(col) == 1
        assert docs.get_aggregate_stats()["embedded_documents"] == 1

        # 3. Modify document -> version 2 replaces version 1 vectors cleanly (no stale points!).
        doc_file.write_text("Solid state electrolyte stability testing results.", encoding="utf-8")
        indexer.start(job_type=JobType.FULL_SCAN)
        indexer.wait_for_idle(timeout=10.0)
        assert vectors.count(col) == 1
        record = docs.list_by_folder(folder.folder_id)[0]
        assert record.active_version == 2
        assert record.embedding_profile == embedder.profile_id

        # 4. Delete document -> Qdrant vector removed too.
        doc_file.unlink()
        indexer.start(job_type=JobType.INCREMENTAL)
        indexer.wait_for_idle(timeout=10.0)
        assert vectors.count(col) == 0
    finally:
        indexer.shutdown()
        vectors.close()
        db.close()


def test_local_model_dir_validation(tmp_path: Path) -> None:
    empty = tmp_path / "empty"
    empty.mkdir()
    assert is_valid_local_model_dir(empty) is False

    (empty / "config.json").write_text("{}", encoding="utf-8")
    assert is_valid_local_model_dir(empty) is False

    (empty / "model.safetensors").write_bytes(b"abc")
    assert is_valid_local_model_dir(empty) is True


def test_download_model_progress_and_cancel(tmp_path: Path, monkeypatch) -> None:
    import sys
    import types

    from lkde.domain.errors import EngineError, ErrorCode
    from lkde.infrastructure.embeddings.bge_m3 import SentenceTransformersEmbeddingProvider

    events: list[dict] = []
    provider = SentenceTransformersEmbeddingProvider(models_root=tmp_path / "models")

    class FakeSibling:
        def __init__(self, size: int) -> None:
            self.size = size

    class FakeInfo:
        siblings = [FakeSibling(100)]

    class FakeHfApi:
        def model_info(self, _repo_id: str, files_metadata: bool = False):
            assert files_metadata is True
            return FakeInfo()

    def fake_snapshot_download(*, repo_id: str, local_dir: str, tqdm_class):
        with tqdm_class(desc="model.safetensors", unit="B", total=100) as bar:
            bar.update(40)
            # Trigger cancel mid-download
            assert provider.cancel_download() is True
            bar.update(20)

    fake_hf = types.ModuleType("huggingface_hub")
    fake_hf.HfApi = FakeHfApi
    fake_hf.snapshot_download = fake_snapshot_download
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hf)

    try:
        provider.download_model(on_progress=events.append)
        raise AssertionError("Expected CANCELLED error")
    except EngineError as exc:
        assert exc.code == ErrorCode.CANCELLED

    assert any(e["state"] == "downloading" and e.get("total_bytes") == 100 for e in events)
    assert any(e["state"] == "downloading" and e.get("downloaded_bytes") == 40 and e.get("percent") == 40.0 for e in events)
    assert events[-1]["state"] == "cancelled"
    assert provider.cancel_download() is False


def test_onnx_provider_pooling_prefixes_and_normalization(tmp_path: Path) -> None:
    import numpy as np

    from lkde.infrastructure.embeddings.catalog import get_preset
    from lkde.infrastructure.embeddings.onnx_provider import (
        OnnxEmbeddingProvider,
        is_valid_onnx_model_dir,
    )

    model_dir = tmp_path / "models" / "multilingual-e5-small-onnx-int8"
    (model_dir / "onnx").mkdir(parents=True)
    (model_dir / "tokenizer.json").write_text("{}", encoding="utf-8")
    (model_dir / "onnx" / "model_quantized.onnx").write_bytes(b"fake")
    assert is_valid_onnx_model_dir(model_dir) is True

    preset = get_preset("multilingual-e5-small-onnx-int8")
    provider = OnnxEmbeddingProvider(preset=preset, models_root=tmp_path / "models")
    seen_texts: list[str] = []

    class FakeEncoded:
        def __init__(self) -> None:
            self.ids = [1, 2, 0]
            self.attention_mask = [1, 1, 0]

    class FakeTokenizer:
        def encode_batch(self, texts: list[str]):
            seen_texts.extend(texts)
            return [FakeEncoded() for _ in texts]

    class FakeSession:
        def run(self, _outputs, feeds):
            bs = feeds["input_ids"].shape[0]
            # token 0 = [3, 4], token 1 = [1, 0], padded token 2 = [100, 100] (must be masked out!)
            hidden = np.tile(np.array([[[3.0, 4.0], [1.0, 0.0], [100.0, 100.0]]], dtype=np.float32), (bs, 1, 1))
            return [hidden]

    provider._session = FakeSession()
    provider._tokenizer = FakeTokenizer()
    provider._input_names = {"input_ids", "attention_mask"}

    doc_vecs = provider.embed_documents(["hello"])
    q_vec = provider.embed_query("world")
    assert seen_texts == ["passage: hello", "query: world"]
    # Mean of [3,4] and [1,0] is [2,2] -> normalized is [1/sqrt(2), 1/sqrt(2)]
    assert abs(doc_vecs[0][0] - math.sqrt(0.5)) < 1e-5
    assert abs(q_vec[1] - math.sqrt(0.5)) < 1e-5
    norm = math.sqrt(sum(x * x for x in doc_vecs[0]))
    assert abs(norm - 1.0) < 1e-5


