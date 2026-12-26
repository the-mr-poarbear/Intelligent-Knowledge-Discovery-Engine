"""Phase 1 core engine application service and RPC handler registration."""

from __future__ import annotations

import logging
import platform
import time
from collections.abc import Callable
from typing import Any

from lkde import PROTOCOL_VERSION, __version__
from lkde.domain.errors import EngineError, ErrorCode
from lkde.domain.models import EnginePaths, ModelStatus, StorageUsage
from lkde.infrastructure.ipc.server import JsonRpcServer
from lkde.infrastructure.logging import configure_logging
from lkde.infrastructure.memory import get_pid, get_process_rss_mb
from lkde.infrastructure.paths import directory_size_bytes, resolve_engine_paths

logger = logging.getLogger("lkde.engine")

DEFAULT_EMBEDDING_MODEL_ID = "BAAI/bge-m3"
DEFAULT_EMBEDDING_LIBRARY = "sentence-transformers"

Notifier = Callable[[str, dict[str, Any]], None]


class EngineService:
    """Manages engine lifecycle and handles Phase 1 RPC operations."""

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
        self._offline_only = True

    def register_handlers(self, server: JsonRpcServer) -> None:
        server.register("system.initialize", self.initialize)
        server.register("system.ping", self.ping)
        server.register("system.get_overview", self.get_overview)
        server.register("system.shutdown", self.shutdown)
        server.register("storage.get_usage", self.get_storage_usage)
        server.register("settings.get_model_status", self.get_model_status)

    def _require_initialized(self) -> EnginePaths:
        if not self._initialized or self._paths is None:
            raise EngineError(
                ErrorCode.ENGINE_NOT_INITIALIZED,
                "Engine must be initialized via 'system.initialize' before calling this method.",
            )
        return self._paths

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
        self._paths = paths
        self._initialized = True
        self._state = "ready"

        logger.info(
            "Engine initialized",
            extra={
                "version": __version__,
                "protocol": PROTOCOL_VERSION,
                "data_dir": str(paths.root),
                "pid": get_pid(),
            },
        )

        self._notifier(
            "system.status",
            {
                "state": self._state,
                "initialized": True,
                "phase": 1,
                "message": "Local engine ready (Phase 1 foundation).",
            },
        )

        return {
            "engine_version": __version__,
            "protocol_version": PROTOCOL_VERSION,
            "pid": get_pid(),
            "python_version": platform.python_version(),
            "platform": sys_platform_label(),
            "phase": 1,
            "paths": paths.to_dict(),
            "capabilities": {
                "indexing": False,
                "embeddings": False,
                "search": False,
                "watcher": False,
                "evaluation": False,
                "model_library": DEFAULT_EMBEDDING_LIBRARY,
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

    def get_storage_usage(self, _params: dict[str, Any]) -> dict[str, int]:
        paths = self._require_initialized()
        usage = StorageUsage(
            sqlite_bytes=directory_size_bytes(paths.db_dir),
            qdrant_bytes=directory_size_bytes(paths.qdrant_dir),
            models_bytes=directory_size_bytes(paths.models_dir),
            logs_bytes=directory_size_bytes(paths.logs_dir),
        )
        return usage.to_dict()

    def get_model_status(self, params: dict[str, Any]) -> dict[str, Any]:
        paths = self._require_initialized()
        model_id = params.get("model_id", DEFAULT_EMBEDDING_MODEL_ID)
        if not isinstance(model_id, str) or not model_id.strip():
            raise EngineError(ErrorCode.INVALID_PARAMS, "Field 'model_id' must be a non-empty string.")

        safe_slug = model_id.replace("/", "--")
        model_dir = paths.models_dir / safe_slug
        is_cached = model_dir.exists() and (
            (model_dir / "config.json").exists()
            or any(model_dir.glob("*.safetensors"))
            or any(model_dir.glob("*.bin"))
        )
        status = ModelStatus(
            model_id=model_id,
            library=DEFAULT_EMBEDDING_LIBRARY,
            local_dir=str(model_dir),
            is_cached=is_cached,
            is_loaded=False,
            device="cpu",
            offline_only=self._offline_only,
            size_bytes=directory_size_bytes(model_dir),
        )
        return status.to_dict()

    def get_overview(self, _params: dict[str, Any]) -> dict[str, Any]:
        paths = self._require_initialized()
        return {
            "engine_state": self._state,
            "engine_version": __version__,
            "phase": 1,
            "pid": get_pid(),
            "uptime_ms": int((time.monotonic() - self._started_at) * 1000),
            "memory_mb": get_process_rss_mb(),
            "paths": paths.to_dict(),
            "stats": {
                "tracked_folders": 0,
                "indexed_documents": 0,
                "total_chunks": 0,
                "failed_documents": 0,
                "pending_changes": 0,
                "last_sync_at": None,
            },
            "storage": self.get_storage_usage({}),
            "model": self.get_model_status({}),
            "recent_activity": [],
        }

    def shutdown(self, _params: dict[str, Any]) -> dict[str, Any]:
        self._state = "stopping"
        logger.info("Engine shutdown requested")
        self._notifier(
            "system.status",
            {"state": self._state, "initialized": self._initialized, "message": "Shutting down."},
        )
        self._on_shutdown()
        return {"ok": True}


def sys_platform_label() -> str:
    return f"{platform.system()} {platform.release()} ({platform.machine()})"
