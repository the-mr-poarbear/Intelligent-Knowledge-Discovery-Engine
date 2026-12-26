"""Lightweight ONNX Runtime embedding provider (supports INT8 quantized models without PyTorch)."""

from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Any

import numpy as np

from lkde.domain.errors import EngineError, ErrorCode
from lkde.domain.models import ModelStatus
from lkde.infrastructure.embeddings.catalog import ModelPreset
from lkde.infrastructure.embeddings.downloader import ProgressCallback, download_hf_repo
from lkde.infrastructure.paths import directory_size_bytes

logger = logging.getLogger("lkde.embeddings.onnx")

_ONNX_CANDIDATES = (
    "onnx/model_quantized.onnx",
    "model_quantized.onnx",
    "onnx/model_int8.onnx",
    "model_int8.onnx",
    "onnx/model.onnx",
    "model.onnx",
)


def find_onnx_model_file(directory: Path) -> Path | None:
    """Locate an ONNX weights file inside a local model directory."""
    if not directory.is_dir():
        return None
    for rel in _ONNX_CANDIDATES:
        candidate = directory / rel
        if candidate.is_file():
            return candidate
    for found in sorted(directory.rglob("*.onnx")):
        if found.is_file():
            return found
    return None


def is_valid_onnx_model_dir(directory: Path) -> bool:
    """Return True if directory contains a tokenizer.json and an .onnx weights file."""
    return (
        directory.is_dir()
        and (directory / "tokenizer.json").is_file()
        and find_onnx_model_file(directory) is not None
    )


class OnnxEmbeddingProvider:
    """
    Runs quantized or FP ONNX embedding models via onnxruntime + tokenizers.

    Zero PyTorch dependency; designed for fast local CPU inference and compact storage.
    """

    def __init__(
        self,
        *,
        preset: ModelPreset,
        models_root: Path,
        local_dir_override: Path | None = None,
    ) -> None:
        self._preset = preset
        self._models_root = models_root
        self._local_dir_override = local_dir_override
        self._lock = threading.Lock()
        self._session: Any = None
        self._tokenizer: Any = None
        self._input_names: set[str] = set()
        self._downloading = False
        self._download_cancel = threading.Event()

    @property
    def preset(self) -> ModelPreset:
        return self._preset

    @property
    def model_id(self) -> str:
        return self._preset.repo_id

    @property
    def dimension(self) -> int:
        return self._preset.dimension

    @property
    def profile_id(self) -> str:
        return self._preset.profile_id

    @property
    def device(self) -> str:
        return "cpu (onnx)"

    @property
    def is_loaded(self) -> bool:
        return self._session is not None

    @property
    def local_dir(self) -> Path:
        if self._local_dir_override is not None:
            return self._local_dir_override
        return self._models_root / self._preset.preset_id

    def set_local_dir(self, path: Path | None) -> None:
        with self._lock:
            self._unload_locked()
            self._local_dir_override = path

    def is_available(self) -> bool:
        return is_valid_onnx_model_dir(self.local_dir)

    def get_status(self) -> ModelStatus:
        target = self.local_dir
        return ModelStatus(
            model_id=self._preset.repo_id,
            library="onnxruntime",
            local_dir=str(target),
            is_cached=is_valid_onnx_model_dir(target),
            is_loaded=self.is_loaded,
            device=self.device,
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
                repo_id=self._preset.repo_id,
                target_dir=self.local_dir,
                cancel_event=self._download_cancel,
                allow_patterns=self._preset.allow_patterns,
                on_progress=on_progress,
            )
            return self.get_status()
        finally:
            with self._lock:
                self._downloading = False

    def _ensure_loaded(self) -> tuple[Any, Any, set[str]]:
        with self._lock:
            if self._session is not None and self._tokenizer is not None:
                return self._session, self._tokenizer, self._input_names
            onnx_file = find_onnx_model_file(self.local_dir)
            tok_file = self.local_dir / "tokenizer.json"
            if onnx_file is None or not tok_file.is_file():
                raise EngineError(
                    ErrorCode.MODEL_UNAVAILABLE,
                    f"ONNX model '{self._preset.label}' is not cached at '{self.local_dir}'. "
                    "Download it or point Settings to an existing local ONNX folder.",
                )
            try:
                import onnxruntime as ort
                import tokenizers as tok_mod
                from tokenizers import Tokenizer
            except ImportError as exc:
                raise EngineError(
                    ErrorCode.MODEL_UNAVAILABLE,
                    "onnxruntime and tokenizers are required. Install engine[onnx].",
                ) from exc

            logger.info(
                "Loading local ONNX embedding model",
                extra={"preset": self._preset.preset_id, "file": str(onnx_file)},
            )
            pad_id, pad_token = _resolve_pad_token(self.local_dir)
            raw_tokenizer = Tokenizer.from_file(str(tok_file))
            if hasattr(raw_tokenizer, "enable_truncation"):
                # tokenizers 0.x API
                raw_tokenizer.enable_truncation(max_length=self._preset.max_length)
                raw_tokenizer.enable_padding(pad_id=pad_id, pad_token=pad_token)
                tokenizer = raw_tokenizer
            else:
                # tokenizers 1.x API
                raw_tokenizer.truncation = tok_mod.Truncation(max_length=self._preset.max_length)
                raw_tokenizer.padding = tok_mod.Padding(pad_id=pad_id, pad_token=pad_token)
                tokenizer = raw_tokenizer.compile()

            # Refine pad_id from actual tokenizer vocab when config didn't specify it.
            resolved_id = tokenizer.token_to_id(pad_token) if hasattr(tokenizer, "token_to_id") else None
            if isinstance(resolved_id, int) and resolved_id != pad_id and not hasattr(raw_tokenizer, "enable_truncation"):
                raw_tokenizer.padding = tok_mod.Padding(pad_id=resolved_id, pad_token=pad_token)
                tokenizer = raw_tokenizer.compile()

            session = ort.InferenceSession(
                str(onnx_file),
                providers=["CPUExecutionProvider"],
            )
            input_names = {inp.name for inp in session.get_inputs()}
            self._session = session
            self._tokenizer = tokenizer
            self._input_names = input_names
            return session, tokenizer, input_names

    def _encode_batch(self, texts: list[str], *, batch_size: int) -> list[list[float]]:
        session, tokenizer, input_names = self._ensure_loaded()
        out: list[list[float]] = []

        for start in range(0, len(texts), max(1, batch_size)):
            chunk = texts[start : start + max(1, batch_size)]
            encoded = tokenizer.encode_batch(chunk)
            input_ids = np.array([e.ids for e in encoded], dtype=np.int64)
            attention_mask = np.array([e.attention_mask for e in encoded], dtype=np.int64)

            feeds: dict[str, Any] = {}
            if "input_ids" in input_names:
                feeds["input_ids"] = input_ids
            if "attention_mask" in input_names:
                feeds["attention_mask"] = attention_mask
            if "token_type_ids" in input_names:
                feeds["token_type_ids"] = np.zeros_like(input_ids, dtype=np.int64)

            outputs = session.run(None, feeds)
            hidden = outputs[0]
            if hidden.ndim == 2:
                pooled = hidden
            elif self._preset.pooling == "mean":
                mask = np.expand_dims(attention_mask, axis=-1).astype(np.float32)
                summed = np.sum(hidden * mask, axis=1)
                denom = np.clip(mask.sum(axis=1), a_min=1e-9, a_max=None)
                pooled = summed / denom
            else:
                # CLS pooling (standard for BGE models)
                pooled = hidden[:, 0, :]

            # L2 normalize for cosine similarity in Qdrant.
            norms = np.linalg.norm(pooled, axis=1, keepdims=True)
            norms = np.clip(norms, a_min=1e-12, a_max=None)
            normalized = (pooled / norms).astype(np.float32)
            out.extend(normalized.tolist())

        return out

    def embed_documents(self, texts: list[str], *, batch_size: int = 16) -> list[list[float]]:
        if not texts:
            return []
        prefix = self._preset.passage_prefix
        prepared = [f"{prefix}{t}" for t in texts] if prefix else texts
        return self._encode_batch(prepared, batch_size=batch_size)

    def embed_query(self, query: str) -> list[float]:
        prefix = self._preset.query_prefix
        prepared = f"{prefix}{query}" if prefix else query
        return self._encode_batch([prepared], batch_size=1)[0]

    def unload(self) -> None:
        with self._lock:
            self._unload_locked()

    def _unload_locked(self) -> None:
        if self._session is not None:
            self._session = None
            self._tokenizer = None
            self._input_names = set()
            logger.info("Unloaded ONNX embedding model", extra={"preset": self._preset.preset_id})


def _resolve_pad_token(model_dir: Path) -> tuple[int, str]:
    """Read exact pad_token and pad_id from local model config (e.g. BGE-M3 uses <pad>=1)."""
    import json

    pad_token = "[PAD]"
    pad_id = 0
    for filename in ("tokenizer_config.json", "special_tokens_map.json"):
        cfg_path = model_dir / filename
        if not cfg_path.is_file():
            continue
        try:
            data = json.loads(cfg_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        raw_pad = data.get("pad_token")
        if isinstance(raw_pad, str) and raw_pad:
            pad_token = raw_pad
        elif isinstance(raw_pad, dict) and isinstance(raw_pad.get("content"), str):
            pad_token = raw_pad["content"]

        decoder = data.get("added_tokens_decoder")
        if isinstance(decoder, dict):
            for tid, meta in decoder.items():
                if isinstance(meta, dict) and meta.get("content") == pad_token:
                    try:
                        pad_id = int(tid)
                        return pad_id, pad_token
                    except ValueError:
                        pass
    return pad_id, pad_token

