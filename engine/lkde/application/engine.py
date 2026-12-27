"""Core engine application service and RPC handler registration (Phase 3 + ONNX presets)."""

from __future__ import annotations

import logging
import platform
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from lkde import PROTOCOL_VERSION, __version__
from lkde.application.change_monitor import ChangeMonitorService
from lkde.application.consistency import ConsistencyChecker
from lkde.application.evaluation import EvaluationService
from lkde.application.indexing import IndexingOrchestrator
from lkde.application.search import RetrievalConfig, SearchService
from lkde.domain.errors import EngineError, ErrorCode
from lkde.domain.models import EnginePaths, JobType, StorageUsage
from lkde.infrastructure.chunking.recursive import RecursiveStructureChunker
from lkde.infrastructure.embeddings.bge_m3 import is_valid_local_model_dir
from lkde.infrastructure.embeddings.catalog import (
    DEFAULT_PRESET_ID,
    get_preset,
    has_preset,
    list_presets,
)
from lkde.infrastructure.embeddings.factory import build_embedding_provider
from lkde.infrastructure.ipc.server import JsonRpcServer
from lkde.infrastructure.logging import configure_logging
from lkde.infrastructure.memory import get_pid, get_process_rss_mb
from lkde.infrastructure.parsers.registry import build_default_parser_registry
from lkde.infrastructure.paths import directory_size_bytes, resolve_engine_paths
from lkde.infrastructure.retrieval.bm25 import Bm25KeywordRetriever
from lkde.infrastructure.retrieval.dense import DenseRetriever
from lkde.infrastructure.retrieval.formatter import ResultFormatter
from lkde.infrastructure.retrieval.query_embedder import QueryEmbedder
from lkde.infrastructure.retrieval.reranker import OnnxCrossEncoderReranker
from lkde.infrastructure.storage.qdrant.store import (
    QdrantLocalVectorStore,
    collection_name_for_profile,
)
from lkde.infrastructure.storage.sqlite.connection import SqliteDatabase
from lkde.infrastructure.storage.sqlite.eval_repository import EvaluationRepository
from lkde.infrastructure.storage.sqlite.migrations import apply_migrations
from lkde.infrastructure.storage.sqlite.repositories import (
    DEFAULT_EXTENSIONS,
    DocumentRepository,
    EventRepository,
    FolderRepository,
    JobRepository,
    SettingsRepository,
)
from lkde.infrastructure.watcher.monitor import WatchdogFolderMonitor

logger = logging.getLogger("lkde.engine")

SETTING_PRESET_KEY = "embedding.preset_id"
SETTING_MODEL_DIR_PREFIX = "embedding.model_dir."
SETTING_RETRIEVAL_CONFIG_KEY = "retrieval.config"
SETTING_RELIABILITY_CONFIG_KEY = "reliability.config"
DEFAULT_RERANKER_DIR_NAME = "bge-reranker-v2-m3-onnx-int8"


def _normalize_reliability_config(raw: dict[str, Any] | None) -> dict[str, Any]:
    data = raw or {}
    return {
        "watch_enabled": bool(data.get("watch_enabled", True)),
        "startup_check_enabled": bool(data.get("startup_check_enabled", True)),
        "debounce_seconds": max(0.3, min(float(data.get("debounce_seconds", 1.0)), 10.0)),
    }

Notifier = Callable[[str, dict[str, Any]], None]


class EngineService:
    """Manages engine lifecycle, SQLite + Qdrant storage, embeddings, and RPC handlers."""

    def __init__(
        self,
        notifier: Notifier | None = None,
        on_shutdown: Callable[[], None] | None = None,
    ) -> None:
        self._notifier = notifier or (lambda _m, _p: None)
        self._on_shutdown = on_shutdown or (lambda: None)
        self._started_at = time.monotonic()
        self._initialized = False
        self._state = "starting"
        self._paths: EnginePaths | None = None

        self._db: SqliteDatabase | None = None
        self._settings: SettingsRepository | None = None
        self._folders: FolderRepository | None = None
        self._documents: DocumentRepository | None = None
        self._jobs: JobRepository | None = None
        self._events: EventRepository | None = None
        self._vectors: QdrantLocalVectorStore | None = None
        self._embedder: Any = None
        self._indexer: IndexingOrchestrator | None = None
        self._search: SearchService | None = None
        self._consistency: ConsistencyChecker | None = None
        self._change_monitor: ChangeMonitorService | None = None
        self._watcher: WatchdogFolderMonitor | None = None
        self._evaluation: EvaluationService | None = None
        self._reliability_config: dict[str, Any] = _normalize_reliability_config(None)
        self._download_thread: threading.Thread | None = None
        self._supported_extensions: tuple[str, ...] = DEFAULT_EXTENSIONS

    def register_handlers(self, server: JsonRpcServer) -> None:
        # System & storage
        server.register("system.initialize", self.initialize)
        server.register("system.ping", self.ping)
        server.register("system.get_overview", self.get_overview)
        server.register("system.shutdown", self.shutdown)
        server.register("storage.get_usage", self.get_storage_usage)
        server.register("storage.rebuild_index", self.storage_rebuild_index)

        # Settings & local model management (Phase 3)
        server.register("settings.list_model_presets", self.settings_list_model_presets)
        server.register("settings.set_model_preset", self.settings_set_model_preset)
        server.register("settings.get_model_status", self.get_model_status)
        server.register("settings.set_model_dir", self.settings_set_model_dir)
        server.register("settings.download_model", self.settings_download_model)
        server.register("settings.cancel_model_download", self.settings_cancel_model_download)

        # Folders (Phase 2)
        server.register("folders.list", self.folders_list)
        server.register("folders.add", self.folders_add)
        server.register("folders.update", self.folders_update)
        server.register("folders.remove", self.folders_remove)

        # Indexing jobs (Phase 2–3)
        server.register("indexing.start", self.indexing_start)
        server.register("indexing.pause", self.indexing_pause)
        server.register("indexing.resume", self.indexing_resume)
        server.register("indexing.cancel", self.indexing_cancel)
        server.register("indexing.get_status", self.indexing_get_status)
        server.register("indexing.list_failed", self.indexing_list_failed)
        server.register("indexing.retry_failed", self.indexing_retry_failed)

        # Documents & activity (Phase 2)
        server.register("documents.list", self.documents_list)
        server.register("documents.list_activity", self.documents_list_activity)
        server.register("documents.get_preview", self.documents_get_preview)
        server.register("documents.reindex", self.documents_reindex)
        server.register("documents.reembed", self.documents_reembed)
        server.register("documents.unindex", self.documents_unindex)
        server.register("documents.reindex_excluded", self.documents_reindex_excluded)

        # Search & retrieval settings (Phase 4)
        server.register("search.query", self.search_query)
        server.register("search.get_facets", self.search_get_facets)
        server.register("settings.get_retrieval_config", self.settings_get_retrieval_config)
        server.register("settings.update_retrieval_config", self.settings_update_retrieval_config)

        # Reliability & monitoring (Phase 5)
        server.register("watcher.get_pending_changes", self.watcher_get_pending_changes)
        server.register("watcher.acknowledge_changes", self.watcher_acknowledge_changes)
        server.register("watcher.run_consistency_check", self.watcher_run_consistency_check)
        server.register("storage.verify_consistency", self.storage_verify_consistency)
        server.register("settings.get_reliability_config", self.settings_get_reliability_config)
        server.register("settings.update_reliability_config", self.settings_update_reliability_config)

        # Evaluation & benchmarks (Phase 6)
        server.register("eval.list_datasets", self.eval_list_datasets)
        server.register("eval.create_dataset", self.eval_create_dataset)
        server.register("eval.delete_dataset", self.eval_delete_dataset)
        server.register("eval.get_dataset", self.eval_get_dataset)
        server.register("eval.add_query", self.eval_add_query)
        server.register("eval.delete_query", self.eval_delete_query)
        server.register("eval.download_miracl", self.eval_download_miracl)
        server.register("eval.cancel_download", self.eval_cancel_download)
        server.register("eval.import_manifest", self.eval_import_manifest)
        server.register("eval.run_comparison", self.eval_run_comparison)
        server.register("eval.list_runs", self.eval_list_runs)
        server.register("eval.get_run", self.eval_get_run)
        server.register("eval.delete_run", self.eval_delete_run)

    def _require_initialized(self) -> EnginePaths:
        if (
            not self._initialized
            or self._paths is None
            or self._settings is None
            or self._folders is None
            or self._documents is None
            or self._jobs is None
            or self._events is None
            or self._vectors is None
            or self._embedder is None
            or self._indexer is None
            or self._search is None
        ):
            raise EngineError(
                ErrorCode.ENGINE_NOT_INITIALIZED,
                "Engine must be initialized via 'system.initialize' before calling this method.",
            )
        return self._paths

    def _model_dir_setting_key(self, preset_id: str) -> str:
        return f"{SETTING_MODEL_DIR_PREFIX}{preset_id}"

    def _model_status_dict(self) -> dict[str, Any]:
        assert self._embedder is not None
        preset = self._embedder.preset
        status = self._embedder.get_status().to_dict()
        status["preset_id"] = preset.preset_id
        status["label"] = preset.label
        status["backend"] = preset.backend
        status["profile_id"] = preset.profile_id
        status["dimension"] = preset.dimension
        status["approx_size_mb"] = preset.approx_size_mb
        status["languages"] = preset.languages
        status["notes"] = preset.notes
        return status

    def initialize(self, params: dict[str, Any]) -> dict[str, Any]:
        client_protocol = params.get("protocol_version", PROTOCOL_VERSION)
        if client_protocol != PROTOCOL_VERSION:
            raise EngineError(
                ErrorCode.VALIDATION_ERROR,
                f"Incompatible protocol version '{client_protocol}'; expected '{PROTOCOL_VERSION}'.",
                {"expected": PROTOCOL_VERSION, "received": client_protocol},
            )

        data_dir = params.get("data_dir")
        if data_dir is not None and not isinstance(data_dir, str):
            raise EngineError(ErrorCode.INVALID_PARAMS, "Field 'data_dir' must be a string.")

        log_level = params.get("log_level", "INFO")
        if not isinstance(log_level, str):
            raise EngineError(ErrorCode.INVALID_PARAMS, "Field 'log_level' must be a string.")

        paths = resolve_engine_paths(data_dir)
        try:
            paths.ensure_exists()
        except OSError as exc:
            raise EngineError(
                ErrorCode.STORAGE_ERROR,
                f"Failed to prepare local data directories: {exc}",
            ) from exc

        configure_logging(paths.log_path, level=log_level)
        self._close_resources()

        try:
            db = SqliteDatabase(paths.sqlite_path)
            schema_version = apply_migrations(db)
            vectors = QdrantLocalVectorStore(paths.qdrant_dir)
        except Exception as exc:
            raise EngineError(
                ErrorCode.STORAGE_ERROR,
                f"Failed to initialize local storage: {exc}",
            ) from exc

        settings = SettingsRepository(db)
        folders = FolderRepository(db)
        documents = DocumentRepository(db)
        jobs = JobRepository(db)
        events = EventRepository(db)
        parser_registry = build_default_parser_registry()
        chunker = RecursiveStructureChunker()

        saved_preset_id = settings.get(SETTING_PRESET_KEY, DEFAULT_PRESET_ID)
        preset = get_preset(saved_preset_id if isinstance(saved_preset_id, str) else DEFAULT_PRESET_ID)
        saved_model_dir = settings.get(self._model_dir_setting_key(preset.preset_id))
        override_path = (
            Path(saved_model_dir)
            if isinstance(saved_model_dir, str) and saved_model_dir.strip()
            else None
        )
        embedder = build_embedding_provider(
            preset=preset,
            models_root=paths.models_dir,
            local_dir_override=override_path,
        )

        recovery = jobs.recover_after_crash()
        if any(recovery.values()):
            logger.info("Startup crash recovery completed", extra=recovery)

        indexer = IndexingOrchestrator(
            folders=folders,
            documents=documents,
            jobs=jobs,
            events=events,
            parser_registry=parser_registry,
            chunker=chunker,
            notifier=self._notifier,
            embedding_provider=embedder,
            vector_store=vectors,
        )

        saved_retrieval = settings.get(SETTING_RETRIEVAL_CONFIG_KEY)
        retrieval_config = RetrievalConfig.from_dict(
            saved_retrieval if isinstance(saved_retrieval, dict) else None
        )
        reranker = OnnxCrossEncoderReranker(paths.models_dir / DEFAULT_RERANKER_DIR_NAME)
        search = SearchService(
            db=db,
            query_embedder=QueryEmbedder(embedder),
            dense_retriever=DenseRetriever(vectors, embedder.profile_id),
            keyword_retriever=Bm25KeywordRetriever(db),
            formatter=ResultFormatter(db),
            reranker=reranker,
            config=retrieval_config,
        )

        self._paths = paths
        self._db = db
        self._settings = settings
        self._folders = folders
        self._documents = documents
        self._jobs = jobs
        self._events = events
        self._vectors = vectors
        self._embedder = embedder
        self._indexer = indexer
        self._search = search

        saved_reliability = settings.get(SETTING_RELIABILITY_CONFIG_KEY)
        reliability_cfg = _normalize_reliability_config(
            saved_reliability if isinstance(saved_reliability, dict) else None
        )
        consistency = ConsistencyChecker(
            db=db,
            folders=folders,
            documents=documents,
            events=events,
            vectors=vectors,
            notifier=self._notifier,
        )

        def _cleanup_vectors(doc_id: str) -> None:
            if self._vectors is not None and self._embedder is not None:
                self._vectors.delete_document(
                    collection_name_for_profile(self._embedder.profile_id), doc_id
                )

        change_monitor = ChangeMonitorService(
            documents=documents,
            events=events,
            notifier=self._notifier,
            vector_cleanup=_cleanup_vectors,
        )
        watcher = WatchdogFolderMonitor(
            on_batch=change_monitor.handle_batch,
            debounce_seconds=reliability_cfg["debounce_seconds"],
        )

        self._consistency = consistency
        self._change_monitor = change_monitor
        self._watcher = watcher
        self._evaluation = EvaluationService(
            db=db,
            eval_repo=EvaluationRepository(db),
            folders=folders,
            search=search,
            paths=paths,
            notifier=self._notifier,
            model_info_fn=self._model_status_dict,
        )
        self._reliability_config = reliability_cfg
        self._supported_extensions = parser_registry.supported_extensions()
        self._initialized = True
        self._state = "ready"

        # Start live monitoring and lightweight offline consistency check in background.
        self._sync_watcher()
        if reliability_cfg["startup_check_enabled"]:
            def _startup_scan() -> None:
                try:
                    col = collection_name_for_profile(embedder.profile_id)
                    consistency.run_startup_check(active_collection=col)
                except Exception:
                    logger.exception("Startup consistency check failed")

            threading.Thread(
                target=_startup_scan, name="lkde-startup-check", daemon=True
            ).start()

        logger.info(
            "Engine initialized",
            extra={
                "version": __version__,
                "protocol": PROTOCOL_VERSION,
                "schema_version": schema_version,
                "preset": preset.preset_id,
                "data_dir": str(paths.root),
                "model_cached": embedder.is_available(),
                "pid": get_pid(),
            },
        )

        self._notifier(
            "system.status",
            {
                "state": self._state,
                "initialized": True,
                "phase": 3,
                "message": f"Local engine ready ({preset.label}).",
            },
        )

        return {
            "engine_version": __version__,
            "protocol_version": PROTOCOL_VERSION,
            "schema_version": schema_version,
            "pid": get_pid(),
            "python_version": platform.python_version(),
            "platform": sys_platform_label(),
            "phase": 6,
            "paths": paths.to_dict(),
            "supported_extensions": list(self._supported_extensions),
            "recovery": recovery,
            "capabilities": {
                "indexing": True,
                "embeddings": True,
                "search": True,
                "watcher": True,
                "evaluation": True,
                "model_library": preset.backend,
            },
        }

    def ping(self, _params: dict[str, Any]) -> dict[str, Any]:
        return {
            "ok": True,
            "state": self._state,
            "initialized": self._initialized,
            "pid": get_pid(),
            "uptime_ms": int((time.monotonic() - self._started_at) * 1000),
            "memory_mb": get_process_rss_mb(),
            "python_version": platform.python_version(),
        }

    def get_storage_usage(self, _params: dict[str, Any]) -> dict[str, Any]:
        paths = self._require_initialized()
        assert self._vectors is not None and self._embedder is not None
        collection = collection_name_for_profile(self._embedder.profile_id)
        usage = StorageUsage(
            sqlite_bytes=directory_size_bytes(paths.db_dir),
            qdrant_bytes=directory_size_bytes(paths.qdrant_dir),
            models_bytes=directory_size_bytes(paths.models_dir),
            logs_bytes=directory_size_bytes(paths.logs_dir),
        )
        data: dict[str, Any] = usage.to_dict()
        data["vector_count"] = self._vectors.count(collection)
        data["collection"] = collection
        return data

    def storage_rebuild_index(self, _params: dict[str, Any]) -> dict[str, Any]:
        self._require_initialized()
        assert self._indexer is not None
        return self._indexer.rebuild_vector_index()

    def settings_list_model_presets(self, _params: dict[str, Any]) -> dict[str, Any]:
        self._require_initialized()
        assert self._embedder is not None
        return {
            "active_preset_id": self._embedder.preset.preset_id,
            "presets": list_presets(),
        }

    def settings_set_model_preset(self, params: dict[str, Any]) -> dict[str, Any]:
        paths = self._require_initialized()
        assert self._settings is not None and self._indexer is not None and self._embedder is not None
        if self._download_thread is not None and self._download_thread.is_alive():
            raise EngineError(
                ErrorCode.JOB_CONFLICT,
                "Cancel or wait for the active model download before switching presets.",
            )
        if self._indexer.is_running():
            raise EngineError(
                ErrorCode.JOB_CONFLICT,
                "Cannot switch embedding preset while an indexing job is running.",
            )
        preset_id = params.get("preset_id")
        if not isinstance(preset_id, str) or not has_preset(preset_id):
            raise EngineError(
                ErrorCode.VALIDATION_ERROR,
                f"Unknown embedding model preset: {preset_id}",
            )
        preset = get_preset(preset_id)
        saved_dir = self._settings.get(self._model_dir_setting_key(preset.preset_id))
        override_path = (
            Path(saved_dir) if isinstance(saved_dir, str) and saved_dir.strip() else None
        )

        new_embedder = build_embedding_provider(
            preset=preset,
            models_root=paths.models_dir,
            local_dir_override=override_path,
        )
        self._indexer.set_embedding_provider(new_embedder)
        assert self._search is not None
        self._search.set_embedding_provider(new_embedder)
        self._embedder.unload()
        self._embedder = new_embedder
        self._settings.set(SETTING_PRESET_KEY, preset.preset_id)

        status = self._model_status_dict()
        self._notifier(
            "model.load_progress",
            {
                "state": "ready",
                "model_id": preset.repo_id,
                "local_dir": status["local_dir"],
                "message": f"Switched embedding model preset to {preset.label}.",
            },
        )
        return {"model": status}

    def get_model_status(self, params: dict[str, Any]) -> dict[str, Any]:
        paths = self._require_initialized()
        assert self._embedder is not None
        requested_model = params.get("model_id")
        if requested_model is None or requested_model == self._embedder.model_id:
            return self._model_status_dict()

        if not isinstance(requested_model, str) or not requested_model.strip():
            raise EngineError(ErrorCode.INVALID_PARAMS, "Field 'model_id' must be a non-empty string.")
        target = paths.models_dir / requested_model.replace("/", "--")
        return {
            "model_id": requested_model,
            "library": self._embedder.preset.backend,
            "local_dir": str(target),
            "is_cached": is_valid_local_model_dir(target),
            "is_loaded": False,
            "device": "cpu",
            "offline_only": True,
            "size_bytes": directory_size_bytes(target),
        }

    def settings_set_model_dir(self, params: dict[str, Any]) -> dict[str, Any]:
        self._require_initialized()
        assert self._embedder is not None and self._settings is not None
        key = self._model_dir_setting_key(self._embedder.preset.preset_id)
        raw_dir = params.get("local_dir")
        if raw_dir is None or (isinstance(raw_dir, str) and not raw_dir.strip()):
            self._settings.delete(key)
            self._embedder.set_local_dir(None)
            return {"model": self._model_status_dict()}

        if not isinstance(raw_dir, str):
            raise EngineError(ErrorCode.INVALID_PARAMS, "Field 'local_dir' must be a string or null.")
        target = Path(raw_dir).expanduser().resolve()
        if not is_valid_local_model_dir(target):
            raise EngineError(
                ErrorCode.VALIDATION_ERROR,
                "Selected folder does not contain a valid PyTorch (config.json + .safetensors/.bin) "
                "or ONNX (tokenizer.json + .onnx) model.",
                {"local_dir": str(target)},
            )
        self._settings.set(key, str(target))
        self._embedder.set_local_dir(target)
        status = self._model_status_dict()
        self._notifier(
            "model.load_progress",
            {
                "state": "ready",
                "model_id": self._embedder.model_id,
                "local_dir": str(target),
                "message": "Local model folder configured.",
            },
        )
        return {"model": status}

    def settings_download_model(self, _params: dict[str, Any]) -> dict[str, Any]:
        self._require_initialized()
        assert self._embedder is not None
        if self._download_thread is not None and self._download_thread.is_alive():
            raise EngineError(ErrorCode.JOB_CONFLICT, "Model download is already running.")

        embedder = self._embedder

        def _worker() -> None:
            try:
                embedder.download_model(
                    on_progress=lambda payload: self._notifier("model.load_progress", payload)
                )
            except EngineError as exc:
                logger.info(
                    "Model download ended without completing",
                    extra={"code": exc.code, "reason": exc.message},
                )

        self._download_thread = threading.Thread(
            target=_worker, name="lkde-model-download", daemon=True
        )
        self._download_thread.start()
        return {"started": True, "model_id": embedder.model_id, "local_dir": str(embedder.local_dir)}

    def settings_cancel_model_download(self, _params: dict[str, Any]) -> dict[str, Any]:
        self._require_initialized()
        assert self._embedder is not None
        return {"cancelling": self._embedder.cancel_download()}

    def get_overview(self, _params: dict[str, Any]) -> dict[str, Any]:
        paths = self._require_initialized()
        assert self._documents is not None and self._events is not None and self._indexer is not None
        stats = self._documents.get_aggregate_stats()
        pending = self._events.list_pending_changes(limit=1)
        stats["pending_changes"] = pending["total"]
        return {
            "engine_state": self._state,
            "engine_version": __version__,
            "phase": 6,
            "pid": get_pid(),
            "uptime_ms": int((time.monotonic() - self._started_at) * 1000),
            "memory_mb": get_process_rss_mb(),
            "paths": paths.to_dict(),
            "stats": stats,
            "storage": self.get_storage_usage({}),
            "model": self.get_model_status({}),
            "model_presets": list_presets(),
            "indexing": self._indexer.get_status(),
            "supported_extensions": list(self._supported_extensions),
            "recent_activity": self._events.list_recent(limit=20),
            "watcher_running": bool(self._watcher and self._watcher.is_running()),
        }

    # --- Folder handlers ---

    def folders_list(self, _params: dict[str, Any]) -> dict[str, Any]:
        self._require_initialized()
        assert self._folders is not None
        return {
            "folders": self._folders.list_folders(),
            "supported_extensions": list(self._supported_extensions),
        }

    def folders_add(self, params: dict[str, Any]) -> dict[str, Any]:
        self._require_initialized()
        assert self._folders is not None
        raw_path = params.get("path")
        if not isinstance(raw_path, str) or not raw_path.strip():
            raise EngineError(ErrorCode.INVALID_PARAMS, "Field 'path' must be a non-empty string.")
        target = Path(raw_path).expanduser()
        if not target.exists() or not target.is_dir():
            raise EngineError(
                ErrorCode.VALIDATION_ERROR,
                f"Folder does not exist or is not a directory: {raw_path}",
            )
        if self._folders.get_by_path(str(target)) is not None:
            raise EngineError(
                ErrorCode.VALIDATION_ERROR,
                f"Folder is already tracked: {raw_path}",
            )
        folder = self._folders.add_folder(
            str(target),
            display_name=params.get("display_name"),
            extensions=params.get("extensions"),
            exclude_globs=params.get("exclude_globs"),
            options=params.get("options"),
        )
        self._sync_watcher()
        return {"folder": folder.to_dict()}

    def folders_update(self, params: dict[str, Any]) -> dict[str, Any]:
        self._require_initialized()
        assert self._folders is not None
        folder_id = params.get("folder_id")
        if not isinstance(folder_id, str) or not folder_id.strip():
            raise EngineError(ErrorCode.INVALID_PARAMS, "Field 'folder_id' is required.")
        updated = self._folders.update_folder(
            folder_id,
            display_name=params.get("display_name"),
            extensions=params.get("extensions"),
            exclude_globs=params.get("exclude_globs"),
            options=params.get("options"),
            is_enabled=params.get("is_enabled"),
        )
        if updated is None:
            raise EngineError(ErrorCode.VALIDATION_ERROR, f"Unknown folder_id: {folder_id}")
        self._sync_watcher()
        return {"folder": updated.to_dict()}

    def folders_remove(self, params: dict[str, Any]) -> dict[str, Any]:
        self._require_initialized()
        assert (
            self._folders is not None
            and self._indexer is not None
            and self._vectors is not None
            and self._embedder is not None
        )
        if self._indexer.is_running():
            raise EngineError(
                ErrorCode.JOB_CONFLICT,
                "Cannot remove a folder while an indexing job is running.",
            )
        folder_id = params.get("folder_id")
        if not isinstance(folder_id, str) or not folder_id.strip():
            raise EngineError(ErrorCode.INVALID_PARAMS, "Field 'folder_id' is required.")
        removed = self._folders.remove_folder(folder_id)
        if not removed:
            raise EngineError(ErrorCode.VALIDATION_ERROR, f"Unknown folder_id: {folder_id}")
        self._vectors.delete_folder(
            collection_name_for_profile(self._embedder.profile_id), folder_id
        )
        self._sync_watcher()
        return {"removed": True, "folder_id": folder_id}

    # --- Indexing job handlers ---

    def indexing_start(self, params: dict[str, Any]) -> dict[str, Any]:
        self._require_initialized()
        assert self._indexer is not None
        job_type = params.get("job_type", str(JobType.INCREMENTAL))
        if job_type not in (str(JobType.INCREMENTAL), str(JobType.FULL_SCAN)):
            raise EngineError(
                ErrorCode.VALIDATION_ERROR,
                f"Invalid job_type '{job_type}'. Expected 'incremental' or 'full_scan'.",
            )
        folder_id = params.get("folder_id")
        if folder_id is not None and not isinstance(folder_id, str):
            raise EngineError(ErrorCode.INVALID_PARAMS, "Field 'folder_id' must be a string.")
        return self._indexer.start(job_type=job_type, folder_id=folder_id)

    def indexing_pause(self, _params: dict[str, Any]) -> dict[str, Any]:
        self._require_initialized()
        assert self._indexer is not None
        return self._indexer.pause()

    def indexing_resume(self, _params: dict[str, Any]) -> dict[str, Any]:
        self._require_initialized()
        assert self._indexer is not None
        return self._indexer.resume()

    def indexing_cancel(self, _params: dict[str, Any]) -> dict[str, Any]:
        self._require_initialized()
        assert self._indexer is not None
        return self._indexer.cancel()

    def indexing_get_status(self, _params: dict[str, Any]) -> dict[str, Any]:
        self._require_initialized()
        assert self._indexer is not None
        return self._indexer.get_status()

    def indexing_list_failed(self, params: dict[str, Any]) -> dict[str, Any]:
        self._require_initialized()
        assert self._documents is not None
        limit = max(1, min(int(params.get("limit", 100)), 500))
        offset = max(0, int(params.get("offset", 0)))
        return self._documents.list_failed(limit=limit, offset=offset)

    def indexing_retry_failed(self, params: dict[str, Any]) -> dict[str, Any]:
        self._require_initialized()
        assert self._indexer is not None
        doc_ids = params.get("document_ids")
        if doc_ids is not None and (
            not isinstance(doc_ids, list) or not all(isinstance(x, str) for x in doc_ids)
        ):
            raise EngineError(
                ErrorCode.INVALID_PARAMS,
                "Field 'document_ids' must be an array of strings.",
            )
        return self._indexer.retry_failed(doc_ids)

    # --- Documents & activity handlers ---

    def documents_list(self, params: dict[str, Any]) -> dict[str, Any]:
        self._require_initialized()
        assert self._documents is not None
        return self._documents.list_documents(
            folder_id=params.get("folder_id") or None,
            status=params.get("status") or None,
            search=params.get("search") or None,
            limit=max(1, min(int(params.get("limit", 200)), 500)),
            offset=max(0, int(params.get("offset", 0))),
        )

    def documents_list_activity(self, params: dict[str, Any]) -> dict[str, Any]:
        self._require_initialized()
        assert self._events is not None
        limit = max(1, min(int(params.get("limit", 30)), 200))
        offset = max(0, int(params.get("offset", 0)))
        return {"items": self._events.list_recent(limit=limit, offset=offset)}

    def documents_get_preview(self, params: dict[str, Any]) -> dict[str, Any]:
        self._require_initialized()
        assert self._documents is not None
        document_id = params.get("document_id")
        if not isinstance(document_id, str) or not document_id.strip():
            raise EngineError(ErrorCode.INVALID_PARAMS, "Field 'document_id' is required.")
        preview = self._documents.get_preview(
            document_id,
            chunk_id=params.get("chunk_id"),
            window=max(1, min(int(params.get("window", 6)), 500)),
        )
        if preview is None:
            raise EngineError(ErrorCode.DOCUMENT_NOT_FOUND, f"Document not found: {document_id}")
        return preview

    def documents_reindex(self, params: dict[str, Any]) -> dict[str, Any]:
        self._require_initialized()
        assert self._indexer is not None
        document_id = params.get("document_id")
        if not isinstance(document_id, str) or not document_id.strip():
            raise EngineError(ErrorCode.INVALID_PARAMS, "Field 'document_id' is required.")
        force_skip = bool(params.get("force_skip_encoding_check", False))
        return self._indexer.reindex_document(
            document_id, force_skip_encoding_check=force_skip
        )

    def documents_reembed(self, params: dict[str, Any]) -> dict[str, Any]:
        self._require_initialized()
        assert self._indexer is not None
        document_id = params.get("document_id")
        if not isinstance(document_id, str) or not document_id.strip():
            raise EngineError(ErrorCode.INVALID_PARAMS, "Field 'document_id' is required.")
        return self._indexer.reembed_document(document_id)

    def documents_unindex(self, params: dict[str, Any]) -> dict[str, Any]:
        self._require_initialized()
        assert self._indexer is not None
        document_id = params.get("document_id")
        if not isinstance(document_id, str) or not document_id.strip():
            raise EngineError(ErrorCode.INVALID_PARAMS, "Field 'document_id' is required.")
        return self._indexer.unindex_document(document_id)

    def documents_reindex_excluded(self, _params: dict[str, Any]) -> dict[str, Any]:
        self._require_initialized()
        assert self._indexer is not None
        return self._indexer.reindex_excluded()

    # --- Search & retrieval handlers (Phase 4) ---

    def search_query(self, params: dict[str, Any]) -> dict[str, Any]:
        self._require_initialized()
        assert self._search is not None
        query = params.get("query")
        if not isinstance(query, str):
            raise EngineError(ErrorCode.INVALID_PARAMS, "Field 'query' must be a string.")
        from lkde.ports.retrieval import RetrievalFilters

        filters = RetrievalFilters.from_dict(params.get("filters"))
        return self._search.search(
            query,
            mode=params.get("mode"),
            use_reranker=params.get("use_reranker"),
            limit=int(params.get("limit", 20)),
            filters=filters,
            rrf_k=params.get("rrf_k"),
            dense_weight=params.get("dense_weight"),
            keyword_weight=params.get("keyword_weight"),
        )

    def search_get_facets(self, _params: dict[str, Any]) -> dict[str, Any]:
        self._require_initialized()
        assert self._search is not None
        return self._search.get_facets()

    def settings_get_retrieval_config(self, _params: dict[str, Any]) -> dict[str, Any]:
        self._require_initialized()
        assert self._search is not None
        return {"config": self._search.get_config().to_dict()}

    def settings_update_retrieval_config(self, params: dict[str, Any]) -> dict[str, Any]:
        self._require_initialized()
        assert self._search is not None and self._settings is not None
        merged = {**self._search.get_config().to_dict(), **params}
        updated = RetrievalConfig.from_dict(merged)
        self._search.set_config(updated)
        self._settings.set(SETTING_RETRIEVAL_CONFIG_KEY, updated.to_dict())
        return {"config": updated.to_dict()}

    # --- Reliability & monitoring handlers (Phase 5) ---

    def _sync_watcher(self) -> None:
        if self._watcher is None or self._folders is None:
            return
        folder_objs = [
            f
            for item in self._folders.list_folders()
            if (f := self._folders.get_folder(item["folder_id"])) is not None
        ]
        self._watcher.sync_folders(
            folder_objs,
            enabled=bool(self._reliability_config.get("watch_enabled", True)),
            debounce_seconds=float(self._reliability_config.get("debounce_seconds", 1.0)),
        )

    def watcher_get_pending_changes(self, params: dict[str, Any]) -> dict[str, Any]:
        self._require_initialized()
        assert self._events is not None
        limit = max(1, min(int(params.get("limit", 50)), 200))
        data = self._events.list_pending_changes(limit=limit)
        data["watcher_running"] = bool(self._watcher and self._watcher.is_running())
        return data

    def watcher_acknowledge_changes(self, params: dict[str, Any]) -> dict[str, Any]:
        self._require_initialized()
        assert self._events is not None and self._indexer is not None and self._documents is not None
        update_index = bool(params.get("update_index", False))
        dismissed_excluded = 0
        if not update_index:
            # Persist dismissed newly-created files as USER_EXCLUDED so they stop re-alerting
            # on refresh and remain manageable in Indexing -> Indexed Files.
            for evt in self._events.list_unacked_events_by_type("created"):
                folder_id = evt.get("folder_id")
                raw_path = evt.get("path")
                if not folder_id or not isinstance(raw_path, str):
                    continue
                p = Path(raw_path)
                if not p.is_file():
                    continue
                resolved = str(p.resolve())
                path_key = resolved.lower()
                existing = self._documents.get_by_path_key(path_key)
                if existing is not None and existing.deleted_at is None:
                    continue
                try:
                    st = p.stat()
                    from lkde.infrastructure.fs.discovery import compute_sha256

                    file_hash = compute_sha256(p)
                except OSError:
                    continue
                if existing is None:
                    new_doc = self._documents.create_document(
                        folder_id=str(folder_id),
                        path=resolved,
                        path_key=path_key,
                        file_size=int(st.st_size),
                        mtime_ns=int(st.st_mtime_ns),
                        os_file_id=None,
                        content_hash=file_hash,
                        status="excluded",
                    )
                    doc_id = new_doc.document_id
                else:
                    doc_id = existing.document_id
                self._documents.mark_status(
                    doc_id,
                    "excluded",
                    error_code="USER_EXCLUDED",
                    error_message="Dismissed from change notification.",
                    clear_chunks=True,
                )
                dismissed_excluded += 1

        ack_count = self._events.acknowledge_pending_changes()
        started_job = None
        if update_index:
            started_job = self._indexer.start(job_type="incremental")
        return {
            "acknowledged": ack_count,
            "dismissed_excluded": dismissed_excluded,
            "job": started_job,
        }

    def watcher_run_consistency_check(self, _params: dict[str, Any]) -> dict[str, Any]:
        self._require_initialized()
        assert self._consistency is not None and self._embedder is not None
        col = collection_name_for_profile(self._embedder.profile_id)
        return self._consistency.run_startup_check(active_collection=col)

    def storage_verify_consistency(self, params: dict[str, Any]) -> dict[str, Any]:
        self._require_initialized()
        assert self._consistency is not None and self._embedder is not None
        col = collection_name_for_profile(self._embedder.profile_id)
        return self._consistency.verify_storage(
            collection=col, repair=bool(params.get("repair", False))
        )

    def settings_get_reliability_config(self, _params: dict[str, Any]) -> dict[str, Any]:
        self._require_initialized()
        return {
            "config": dict(self._reliability_config),
            "watcher_running": bool(self._watcher and self._watcher.is_running()),
        }

    def settings_update_reliability_config(self, params: dict[str, Any]) -> dict[str, Any]:
        self._require_initialized()
        assert self._settings is not None
        merged = {**self._reliability_config, **params}
        updated = _normalize_reliability_config(merged)
        self._reliability_config = updated
        self._settings.set(SETTING_RELIABILITY_CONFIG_KEY, updated)
        self._sync_watcher()
        return {
            "config": dict(updated),
            "watcher_running": bool(self._watcher and self._watcher.is_running()),
        }

    # --- Evaluation handlers (Phase 6) ---

    def _require_eval(self) -> EvaluationService:
        self._require_initialized()
        assert self._evaluation is not None
        return self._evaluation

    def eval_list_datasets(self, _params: dict[str, Any]) -> dict[str, Any]:
        return {"datasets": self._require_eval().list_datasets()}

    def eval_create_dataset(self, params: dict[str, Any]) -> dict[str, Any]:
        name = params.get("name")
        if not isinstance(name, str) or not name.strip():
            raise EngineError(ErrorCode.INVALID_PARAMS, "Field 'name' must be a non-empty string.")
        return {"dataset": self._require_eval().create_custom_dataset(name)}

    def eval_delete_dataset(self, params: dict[str, Any]) -> dict[str, Any]:
        dataset_id = str(params.get("dataset_id", "")).strip()
        if not dataset_id:
            raise EngineError(ErrorCode.INVALID_PARAMS, "Field 'dataset_id' is required.")
        return {"deleted": self._require_eval().delete_dataset(dataset_id), "dataset_id": dataset_id}

    def eval_get_dataset(self, params: dict[str, Any]) -> dict[str, Any]:
        dataset_id = str(params.get("dataset_id", "")).strip()
        if not dataset_id:
            raise EngineError(ErrorCode.INVALID_PARAMS, "Field 'dataset_id' is required.")
        return self._require_eval().get_dataset_details(dataset_id)

    def eval_add_query(self, params: dict[str, Any]) -> dict[str, Any]:
        dataset_id = str(params.get("dataset_id", "")).strip()
        query_text = str(params.get("query_text", "")).strip()
        refs = params.get("relevant_doc_refs")
        if not dataset_id or not query_text or not isinstance(refs, list):
            raise EngineError(
                ErrorCode.INVALID_PARAMS,
                "Fields 'dataset_id', 'query_text', and 'relevant_doc_refs' (list) are required.",
            )
        return {
            "query": self._require_eval().add_query(
                dataset_id=dataset_id,
                query_text=query_text,
                relevant_doc_refs=refs,
                query_id=params.get("query_id"),
            )
        }

    def eval_delete_query(self, params: dict[str, Any]) -> dict[str, Any]:
        dataset_id = str(params.get("dataset_id", "")).strip()
        query_id = str(params.get("query_id", "")).strip()
        if not dataset_id or not query_id:
            raise EngineError(ErrorCode.INVALID_PARAMS, "Fields 'dataset_id' and 'query_id' are required.")
        return {"deleted": self._require_eval().delete_query(dataset_id, query_id)}

    def eval_download_miracl(self, params: dict[str, Any]) -> dict[str, Any]:
        folder_path = params.get("folder_path")
        if not isinstance(folder_path, str) or not folder_path.strip():
            raise EngineError(ErrorCode.INVALID_PARAMS, "Field 'folder_path' must be a non-empty string.")
        return self._require_eval().start_miracl_download(
            folder_path=folder_path,
            max_queries=int(params.get("max_queries", 50)),
            name=params.get("name"),
        )

    def eval_cancel_download(self, _params: dict[str, Any]) -> dict[str, Any]:
        return {"cancelling": self._require_eval().cancel_download()}

    def eval_import_manifest(self, params: dict[str, Any]) -> dict[str, Any]:
        folder_path = params.get("folder_path")
        if not isinstance(folder_path, str) or not folder_path.strip():
            raise EngineError(ErrorCode.INVALID_PARAMS, "Field 'folder_path' must be a non-empty string.")
        return {
            "dataset": self._require_eval().import_exported_folder(
                folder_path, name=params.get("name")
            )
        }

    def eval_run_comparison(self, params: dict[str, Any]) -> dict[str, Any]:
        dataset_id = str(params.get("dataset_id", "")).strip()
        if not dataset_id:
            raise EngineError(ErrorCode.INVALID_PARAMS, "Field 'dataset_id' is required.")
        runs = self._require_eval().run_comparison(
            dataset_id=dataset_id,
            modes=params.get("modes"),
            k=int(params.get("k", 10)),
            relevance_mode=str(params.get("relevance_mode", "strict")),
            short_chunk_penalty_enabled=params.get("short_chunk_penalty_enabled"),
            label_prefix=params.get("label_prefix"),
        )
        return {"runs": runs}

    def eval_list_runs(self, params: dict[str, Any]) -> dict[str, Any]:
        dataset_id = params.get("dataset_id")
        limit = int(params.get("limit", 50))
        return {
            "runs": self._require_eval().list_runs(
                dataset_id=str(dataset_id) if dataset_id else None,
                limit=limit,
            )
        }

    def eval_get_run(self, params: dict[str, Any]) -> dict[str, Any]:
        run_id = str(params.get("run_id", "")).strip()
        if not run_id:
            raise EngineError(ErrorCode.INVALID_PARAMS, "Field 'run_id' is required.")
        return self._require_eval().get_run_details(run_id)

    def eval_delete_run(self, params: dict[str, Any]) -> dict[str, Any]:
        run_id = str(params.get("run_id", "")).strip()
        if not run_id:
            raise EngineError(ErrorCode.INVALID_PARAMS, "Field 'run_id' is required.")
        return {"deleted": self._require_eval().delete_run(run_id)}

    def shutdown(self, _params: dict[str, Any]) -> dict[str, Any]:
        self._state = "stopping"
        logger.info("Engine shutdown requested")
        self._close_resources()
        self._notifier(
            "system.status",
            {"state": self._state, "initialized": self._initialized, "message": "Shutting down."},
        )
        self._on_shutdown()
        return {"ok": True}

    def _close_resources(self) -> None:
        if self._watcher is not None:
            self._watcher.stop()
            self._watcher = None
        self._change_monitor = None
        self._consistency = None
        self._evaluation = None
        if self._indexer is not None:
            self._indexer.shutdown()
            self._indexer = None
        if self._embedder is not None:
            self._embedder.unload()
            self._embedder = None
        self._search = None
        if self._vectors is not None:
            self._vectors.close()
            self._vectors = None
        if self._db is not None:
            self._db.close()
            self._db = None


def sys_platform_label() -> str:
    return f"{platform.system()} {platform.release()} ({platform.machine()})"
