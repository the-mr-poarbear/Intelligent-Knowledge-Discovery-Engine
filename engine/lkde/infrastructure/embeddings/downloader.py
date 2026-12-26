"""Shared cancellable HuggingFace repo downloader with byte-level progress events."""

from __future__ import annotations

import fnmatch
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from lkde.domain.errors import EngineError, ErrorCode

ProgressCallback = Callable[[dict[str, Any]], None]
_PROGRESS_INTERVAL_SEC = 0.25


class DownloadCancelledError(Exception):
    """Internal signal raised inside tqdm callback to abort downloads promptly."""


def _matches_allow_patterns(filename: str, patterns: tuple[str, ...]) -> bool:
    if not patterns:
        return True
    return any(fnmatch.fnmatch(filename, pat) for pat in patterns)


def download_hf_repo(
    *,
    repo_id: str,
    target_dir: Path,
    cancel_event: threading.Event,
    allow_patterns: tuple[str, ...] = (),
    on_progress: ProgressCallback | None = None,
) -> None:
    """Download a HuggingFace repo (or filtered files) into target_dir with cancel support."""
    target_dir.mkdir(parents=True, exist_ok=True)
    emit = on_progress or (lambda _p: None)
    emit(
        {
            "state": "downloading",
            "model_id": repo_id,
            "local_dir": str(target_dir),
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
                "huggingface-hub is not installed. Install engine[onnx] or engine[ai] first.",
            ) from exc

        total_bytes = 0
        try:
            info = HfApi().model_info(repo_id, files_metadata=True)
            total_bytes = sum(
                int(s.size or 0)
                for s in (info.siblings or [])
                if _matches_allow_patterns(str(s.rfilename), allow_patterns)
            )
        except Exception:
            total_bytes = 0

        progress_lock = threading.Lock()
        state_box: dict[str, Any] = {
            "downloaded_bytes": 0,
            "total_bytes": total_bytes,
            "current_file": None,
            "last_emit": 0.0,
        }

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
                    "model_id": repo_id,
                    "local_dir": str(target_dir),
                    "downloaded_bytes": dl,
                    "total_bytes": tot,
                    "percent": pct,
                    "current_file": state_box["current_file"],
                    "message": msg or (
                        f"Downloading {state_box['current_file']} ({pct:.1f}%)"
                        if state_box["current_file"] and tot > 0
                        else f"Downloading {repo_id}..."
                    ),
                }
            )

        class _TrackingTqdm:
            """Minimal tqdm-compatible hook with cancel support."""

            def __init__(self, *args: Any, **kwargs: Any) -> None:
                self.iterable = args[0] if args else kwargs.get("iterable")
                self.desc = str(kwargs.get("desc") or "")
                self.unit = str(kwargs.get("unit") or "")
                self.n = int(kwargs.get("initial") or 0)
                self.total = int(kwargs.get("total") or 0)
                self._is_bytes = self.unit in ("B", "iB")
                if cancel_event.is_set():
                    raise DownloadCancelledError()
                if self._is_bytes:
                    with progress_lock:
                        if self.desc:
                            state_box["current_file"] = self.desc
                        if self.n > 0:
                            state_box["downloaded_bytes"] += self.n
                        if state_box["total_bytes"] == 0 and self.total > 0:
                            state_box["total_bytes"] = self.total
                        _maybe_emit(force=True)

            def __iter__(self) -> Any:
                if self.iterable is None:
                    return
                for item in self.iterable:
                    if cancel_event.is_set():
                        raise DownloadCancelledError()
                    yield item
                    self.update(1)

            def __enter__(self) -> _TrackingTqdm:
                return self

            def __exit__(self, *_exc: Any) -> None:
                self.close()

            def update(self, n: int = 1) -> None:
                if cancel_event.is_set():
                    raise DownloadCancelledError()
                delta = int(n)
                self.n += delta
                if self._is_bytes and delta != 0:
                    with progress_lock:
                        state_box["downloaded_bytes"] = max(
                            0, int(state_box["downloaded_bytes"]) + delta
                        )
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
            raise DownloadCancelledError()

        snapshot_kwargs: dict[str, Any] = {
            "repo_id": repo_id,
            "local_dir": str(target_dir),
            "tqdm_class": _TrackingTqdm,
        }
        if allow_patterns:
            snapshot_kwargs["allow_patterns"] = list(allow_patterns)

        snapshot_download(**snapshot_kwargs)
        emit(
            {
                "state": "completed",
                "model_id": repo_id,
                "local_dir": str(target_dir),
                "downloaded_bytes": int(state_box["downloaded_bytes"]),
                "total_bytes": max(int(state_box["total_bytes"]), int(state_box["downloaded_bytes"])),
                "percent": 100.0,
                "current_file": None,
                "message": "Model cached locally.",
            }
        )
    except DownloadCancelledError:
        emit(
            {
                "state": "cancelled",
                "model_id": repo_id,
                "local_dir": str(target_dir),
                "message": "Download cancelled.",
            }
        )
        raise EngineError(ErrorCode.CANCELLED, "Model download cancelled by user.") from None
    except EngineError:
        emit({"state": "error", "model_id": repo_id, "message": "Download failed."})
        raise
    except Exception as exc:
        emit({"state": "error", "model_id": repo_id, "message": str(exc)})
        raise EngineError(
            ErrorCode.MODEL_UNAVAILABLE,
            f"Failed to download model '{repo_id}': {exc}",
        ) from exc
