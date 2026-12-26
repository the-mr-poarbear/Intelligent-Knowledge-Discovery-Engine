"""BGE-M3 embedding provider powered by sentence-transformers (strictly offline after setup)."""

from __future__ import annotations

import logging
import re
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

from lkde.domain.errors import EngineError, ErrorCode
from lkde.domain.models import ModelStatus
from lkde.infrastructure.paths import directory_size_bytes

logger = logging.getLogger("lkde.embeddings")

DEFAULT_MODEL_ID = "BAAI/bge-m3"
DEFAULT_DIMENSION = 1024
DEFAULT_PROFILE_VERSION = "v1"
_PROGRESS_INTERVAL_SEC = 0.25

ProgressCallback = Callable[[dict[str, Any]], None]


class _DownloadCancelled(Exception):
    """Internal signal raised inside tqdm callback to abort download promptly."""


def model_slug(model_id: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", model_id.lower()).strip("_")


def profile_id_for_model(model_id: str, dimension: int, version: str = DEFAULT_PROFILE_VERSION) -> str:
    short = model_id.split("/")[-1].lower()
    return f"{short}:{dimension}:{version}"


def is_valid_local_model_dir(path: Path) -> bool:
    """Return True if path looks like a complete local HuggingFace/sentence-transformers model."""
    if not path.is_dir():
        return False
    has_config = (path / "config.json").is_file()
    has_weights = any(path.glob("*.safetensors")) or any(path.glob("*.bin"))
    return has_config and has_weights


class SentenceTransformersEmbeddingProvider:
    """
    Lazy-loaded local embedding provider using sentence-transformers.

    Never downloads weights automatically during indexing or search; downloads happen
    only when download_model() is explicitly invoked by the user.
    """

    def __init__(
        self,
        *,
        models_root: Path,
        model_id: str = DEFAULT_MODEL_ID,
        dimension: int = DEFAULT_DIMENSION,
        local_dir_override: Path | None = None,
    ) -> None:
        self._models_root = models_root
        self._model_id = model_id
        self._dimension = dimension
        self._local_dir_override = local_dir_override
        self._lock = threading.Lock()
        self._model: Any = None
        self._device = "cpu"
        self._downloading = False
        self._download_cancel = threading.Event()

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def dimension(self) -> int:
        return self._dimension

    @property
    def profile_id(self) -> str:
        return profile_id_for_model(self._model_id, self._dimension)

    @property
    def device(self) -> str:
        return self._device

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @property
    def local_dir(self) -> Path:
        if self._local_dir_override is not None:
            return self._local_dir_override
        return self._models_root / self._model_id.replace("/", "--")

    def set_local_dir(self, path: Path | None) -> None:
        with self._lock:
            self._unload_locked()
            self._local_dir_override = path

    def is_available(self) -> bool:
        return is_valid_local_model_dir(self.local_dir)

    def get_status(self) -> ModelStatus:
        target = self.local_dir
        return ModelStatus(
            model_id=self._model_id,
            library="sentence-transformers",
            local_dir=str(target),
            is_cached=is_valid_local_model_dir(target),
            is_loaded=self.is_loaded,
            device=self._device,
            offline_only=True,
            size_bytes=directory_size_bytes(target),
        )

    def cancel_download(self) -> bool:
        """Signal an in-progress download to abort cooperatively."""
        with self._lock:
            if not self._downloading:
                return False
            self._download_cancel.set()
            return True

    def download_model(self, on_progress: ProgressCallback | None = None) -> ModelStatus:
        """Explicit user-initiated download of model weights into local_dir."""
        import time

        with self._lock:
            if self._downloading:
                raise EngineError(ErrorCode.JOB_CONFLICT, "Model download is already in progress.")
            self._downloading = True
            self._download_cancel.clear()

        target = self.local_dir
        target.mkdir(parents=True, exist_ok=True)
        emit = on_progress or (lambda _p: None)
        emit(
            {
                "state": "downloading",
                "model_id": self._model_id,
                "local_dir": str(target),
                "downloaded_bytes": 0,
                "total_bytes": 0,
                "percent": 0.0,
                "current_file": None,
                "message": "Fetching model metadata...",
            }
        )

        try:
            try:
                from huggingface_hub import HfApi, snapshot_download
            except ImportError as exc:
                raise EngineError(
                    ErrorCode.MODEL_UNAVAILABLE,
                    "sentence-transformers / huggingface-hub is not installed. "
                    "Install the optional [ai] extras first.",
                ) from exc

            total_bytes = 0
            try:
                info = HfApi().model_info(self._model_id, files_metadata=True)
                total_bytes = sum(int(s.size or 0) for s in (info.siblings or []))
            except Exception:
                total_bytes = 0

            cancel_event = self._download_cancel
            progress_lock = threading.Lock()
            state_box: dict[str, Any] = {
                "downloaded_bytes": 0,
                "total_bytes": total_bytes,
                "current_file": None,
                "last_emit": 0.0,
            }
            model_id = self._model_id

            def _maybe_emit(*, force: bool = False, msg: str | None = None) -> None:
                now = time.monotonic()
                if not force and (now - state_box["last_emit"]) < _PROGRESS_INTERVAL_SEC:
                    return
                state_box["last_emit"] = now
                dl = int(state_box["downloaded_bytes"])
                tot = int(state_box["total_bytes"])
                pct = round(min(100.0, (dl / tot) * 100.0), 1) if tot > 0 else 0.0
                emit(
                    {
                        "state": "downloading",
                        "model_id": model_id,
                        "local_dir": str(target),
                        "downloaded_bytes": dl,
                        "total_bytes": tot,
                        "percent": pct,
                        "current_file": state_box["current_file"],
                        "message": msg or (
                            f"Downloading {state_box['current_file']} ({pct:.1f}%)"
                            if state_box["current_file"] and tot > 0
                            else f"Downloading {model_id}..."
                        ),
                    }
                )

            class _TrackingTqdm:
                """Minimal tqdm-compatible progress hook with cancel support."""

                def __init__(self, *args: Any, **kwargs: Any) -> None:
                    self.iterable = args[0] if args else kwargs.get("iterable")
                    self.desc = str(kwargs.get("desc") or "")
                    self.unit = str(kwargs.get("unit") or "")
                    self.n = int(kwargs.get("initial") or 0)
                    self.total = int(kwargs.get("total") or 0)
                    self._is_bytes = self.unit in ("B", "iB")
                    if cancel_event.is_set():
                        raise _DownloadCancelled()
                    if self._is_bytes and self.desc:
                        with progress_lock:
                            state_box["current_file"] = self.desc
                            if state_box["total_bytes"] == 0 and self.total > 0:
                                state_box["total_bytes"] = self.total
                            _maybe_emit(force=True)

                def __iter__(self) -> Any:
                    if self.iterable is None:
                        return
                    for item in self.iterable:
                        if cancel_event.is_set():
                            raise _DownloadCancelled()
                        yield item
                        self.update(1)

                def __enter__(self) -> _TrackingTqdm:
                    return self

                def __exit__(self, *_exc: Any) -> None:
                    self.close()

                def update(self, n: int = 1) -> None:
                    if cancel_event.is_set():
                        raise _DownloadCancelled()
                    self.n += int(n)
                    if self._is_bytes and n > 0:
                        with progress_lock:
                            state_box["downloaded_bytes"] += int(n)
                            _maybe_emit()

                def close(self) -> None:
                    if self._is_bytes:
                        with progress_lock:
                            _maybe_emit(force=True)

                def set_description(self, desc: str | None = None, **_kw: Any) -> None:
                    if desc:
                        self.desc = desc

                def refresh(self, *_a: Any, **_kw: Any) -> None:
                    pass

                @classmethod
                def get_lock(cls) -> threading.Lock:
                    return progress_lock

                @classmethod
                def set_lock(cls, _lock: Any) -> None:
                    pass

            if cancel_event.is_set():
                raise _DownloadCancelled()

            snapshot_download(
                repo_id=self._model_id,
                local_dir=str(target),
                tqdm_class=_TrackingTqdm,
            )
            emit(
                {
                    "state": "completed",
                    "model_id": self._model_id,
                    "local_dir": str(target),
                    "downloaded_bytes": int(state_box["downloaded_bytes"]),
                    "total_bytes": max(int(state_box["total_bytes"]), int(state_box["downloaded_bytes"])),
                    "percent": 100.0,
                    "current_file": None,
                    "message": "Model cached locally.",
                }
            )
            return self.get_status()
        except _DownloadCancelled:
            emit(
                {
                    "state": "cancelled",
                    "model_id": self._model_id,
                    "local_dir": str(target),
                    "message": "Download cancelled.",
                }
            )
            raise EngineError(ErrorCode.CANCELLED, "Model download cancelled by user.") from None
        except EngineError:
            emit({"state": "error", "model_id": self._model_id, "message": "Download failed."})
            raise
        except Exception as exc:
            emit({"state": "error", "model_id": self._model_id, "message": str(exc)})
            raise EngineError(
                ErrorCode.MODEL_UNAVAILABLE,
                f"Failed to download model '{self._model_id}': {exc}",
            ) from exc
        finally:
            with self._lock:
                self._downloading = False

    def _ensure_loaded(self) -> Any:
        with self._lock:
            if self._model is not None:
                return self._model
            if not self.is_available():
                raise EngineError(
                    ErrorCode.MODEL_UNAVAILABLE,
                    f"Model '{self._model_id}' is not cached at '{self.local_dir}'. "
                    "Download it or point Settings to an existing local model folder.",
                )
            try:
                import torch
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise EngineError(
                    ErrorCode.MODEL_UNAVAILABLE,
                    "sentence-transformers and torch are required to generate embeddings. "
                    "Install with: pip install --index-url https://download.pytorch.org/whl/cpu torch "
                    "&& pip install -e 'engine[ai]'",
                ) from exc

            device = "cuda" if torch.cuda.is_available() else "cpu"
            logger.info(
                "Loading local embedding model",
                extra={"model_id": self._model_id, "local_dir": str(self.local_dir), "device": device},
            )
            self._model = SentenceTransformer(
                str(self.local_dir),
                device=device,
                local_files_only=True,
            )
            self._device = device
            return self._model

    def embed_documents(self, texts: list[str], *, batch_size: int = 16) -> list[list[float]]:
        if not texts:
            return []
        model = self._ensure_loaded()
        vectors = model.encode(
            texts,
            batch_size=max(1, batch_size),
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return [vec.tolist() for vec in vectors]

    def embed_query(self, query: str) -> list[float]:
        model = self._ensure_loaded()
        vec = model.encode(
            [query],
            batch_size=1,
            normalize_embeddings=True,
            show_progress_bar=False,
        )[0]
        return vec.tolist()

    def unload(self) -> None:
        with self._lock:
            self._unload_locked()

    def _unload_locked(self) -> None:
        if self._model is not None:
            self._model = None
            logger.info("Unloaded embedding model from memory", extra={"model_id": self._model_id})
