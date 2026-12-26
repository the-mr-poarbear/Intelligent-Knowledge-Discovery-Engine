"""PyTorch / sentence-transformers embedding provider (strictly offline after setup)."""

from __future__ import annotations

import logging
import re
import threading
from pathlib import Path
from typing import Any

from lkde.domain.errors import EngineError, ErrorCode
from lkde.domain.models import ModelStatus
from lkde.infrastructure.embeddings.catalog import ModelPreset, get_preset
from lkde.infrastructure.embeddings.downloader import ProgressCallback, download_hf_repo
from lkde.infrastructure.embeddings.onnx_provider import is_valid_onnx_model_dir
from lkde.infrastructure.paths import directory_size_bytes

logger = logging.getLogger("lkde.embeddings")

DEFAULT_MODEL_ID = "BAAI/bge-m3"
DEFAULT_DIMENSION = 1024
DEFAULT_PROFILE_VERSION = "v1"


def model_slug(model_id: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", model_id.lower()).strip("_")


def profile_id_for_model(
    model_id: str, dimension: int, version: str = DEFAULT_PROFILE_VERSION
) -> str:
    short = model_id.split("/")[-1].lower()
    return f"{short}:{dimension}:{version}"


def is_valid_local_model_dir(path: Path) -> bool:
    """Return True if path looks like a complete local PyTorch or ONNX model folder."""
    if not path.is_dir():
        return False
    has_config = (path / "config.json").is_file()
    has_weights = any(path.glob("*.safetensors")) or any(path.glob("*.bin"))
    if has_config and has_weights:
        return True
    return is_valid_onnx_model_dir(path)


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
        preset: ModelPreset | None = None,
        local_dir_override: Path | None = None,
    ) -> None:
        self._preset = preset or get_preset("bge-m3")
        self._models_root = models_root
        self._model_id = preset.repo_id if preset else model_id
        self._dimension = preset.dimension if preset else dimension
        self._local_dir_override = local_dir_override
        self._lock = threading.Lock()
        self._model: Any = None
        self._device = "cpu"
        self._downloading = False
        self._download_cancel = threading.Event()

    @property
    def preset(self) -> ModelPreset:
        return self._preset

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def dimension(self) -> int:
        return self._dimension

    @property
    def profile_id(self) -> str:
        return self._preset.profile_id if self._preset else profile_id_for_model(self._model_id, self._dimension)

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
        target = self.local_dir
        return (
            target.is_dir()
            and (target / "config.json").is_file()
            and (any(target.glob("*.safetensors")) or any(target.glob("*.bin")))
        )

    def get_status(self) -> ModelStatus:
        target = self.local_dir
        return ModelStatus(
            model_id=self._model_id,
            library="sentence-transformers",
            local_dir=str(target),
            is_cached=self.is_available(),
            is_loaded=self.is_loaded,
            device=self._device,
            offline_only=True,
            size_bytes=directory_size_bytes(target),
        )

    def cancel_download(self) -> bool:
        with self._lock:
            if not self._downloading:
                return False
            self._download_cancel.set()
            return True

    def download_model(self, on_progress: ProgressCallback | None = None) -> ModelStatus:
        with self._lock:
            if self._downloading:
                raise EngineError(ErrorCode.JOB_CONFLICT, "Model download is already in progress.")
            self._downloading = True
            self._download_cancel.clear()
        try:
            download_hf_repo(
                repo_id=self._model_id,
                target_dir=self.local_dir,
                cancel_event=self._download_cancel,
                allow_patterns=self._preset.allow_patterns,
                on_progress=on_progress,
            )
            return self.get_status()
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
                    "sentence-transformers and torch are required for PyTorch models. "
                    "Switch to an ONNX INT8 preset for zero-PyTorch CPU inference, or install engine[ai].",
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
        prefix = self._preset.passage_prefix
        prepared = [f"{prefix}{t}" for t in texts] if prefix else texts
        model = self._ensure_loaded()
        vectors = model.encode(
            prepared,
            batch_size=max(1, batch_size),
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return [vec.tolist() for vec in vectors]

    def embed_query(self, query: str) -> list[float]:
        prefix = self._preset.query_prefix
        prepared = f"{prefix}{query}" if prefix else query
        model = self._ensure_loaded()
        vec = model.encode(
            [prepared],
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
