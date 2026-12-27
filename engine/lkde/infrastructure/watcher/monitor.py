"""Debounced Watchdog filesystem monitor coalescing editor save bursts."""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from watchdog.events import FileSystemEvent, FileSystemEventHandler
from watchdog.observers import Observer

from lkde.domain.models import TrackedFolder
from lkde.infrastructure.fs.discovery import _matches_any_glob

logger = logging.getLogger("lkde.watcher")


@dataclass(frozen=True, slots=True)
class FsChangeEvent:
    event_type: str  # 'created' | 'modified' | 'renamed' | 'deleted'
    folder_id: str
    path: str
    old_path: str | None = None


BatchCallback = Callable[[list[FsChangeEvent]], None]


class _DebouncedEventBuffer:
    """Coalesces rapid filesystem events per normalized path key over a quiet window."""

    def __init__(self, debounce_seconds: float, on_batch: BatchCallback) -> None:
        self._debounce_sec = max(0.2, float(debounce_seconds))
        self._on_batch = on_batch
        self._lock = threading.Lock()
        self._pending: dict[str, FsChangeEvent] = {}
        self._timer: threading.Timer | None = None
        self._stopped = False

    def set_debounce(self, seconds: float) -> None:
        with self._lock:
            self._debounce_sec = max(0.2, float(seconds))

    def push(self, event: FsChangeEvent) -> None:
        key = event.path.lower()
        with self._lock:
            if self._stopped:
                return
            existing = self._pending.get(key)
            if existing is None:
                self._pending[key] = event
            elif existing.event_type == "created" and event.event_type == "modified":
                # Keep 'created' when a newly created file finishes writing immediately.
                self._pending[key] = existing
            elif existing.event_type == "created" and event.event_type == "deleted":
                # Temp file appeared and disappeared inside the quiet window -> ignore completely.
                self._pending.pop(key, None)
            elif event.event_type == "renamed":
                if event.old_path:
                    self._pending.pop(event.old_path.lower(), None)
                self._pending[key] = event
            else:
                self._pending[key] = event

            if self._timer is not None:
                self._timer.cancel()
            self._timer = threading.Timer(self._debounce_sec, self._flush)
            self._timer.daemon = True
            self._timer.start()

    def _flush(self) -> None:
        with self._lock:
            if self._stopped or not self._pending:
                self._timer = None
                return
            batch = list(self._pending.values())
            self._pending.clear()
            self._timer = None
        try:
            self._on_batch(batch)
        except Exception:
            logger.exception("Error while processing debounced filesystem event batch")

    def stop(self) -> None:
        with self._lock:
            self._stopped = True
            if self._timer is not None:
                self._timer.cancel()
                self._timer = None
            self._pending.clear()


class _FolderEventHandler(FileSystemEventHandler):
    def __init__(self, folder: TrackedFolder, buffer: _DebouncedEventBuffer) -> None:
        super().__init__()
        self._folder = folder
        self._root = Path(folder.path).resolve()
        self._allowed_exts = {e.lower() for e in folder.extensions}
        self._buffer = buffer

    def _is_tracked(self, raw_path: str) -> bool:
        path = Path(raw_path)
        name = path.name
        if not name or name.startswith("~$"):
            return False
        if path.suffix.lower() not in self._allowed_exts:
            return False
        try:
            rel_posix = path.resolve(strict=False).relative_to(self._root).as_posix()
        except ValueError:
            return False
        return not _matches_any_glob(rel_posix, name, self._folder.exclude_globs)

    def _norm(self, raw_path: str) -> str:
        return str(Path(raw_path).resolve(strict=False))

    def on_created(self, event: FileSystemEvent) -> None:
        if event.is_directory:
            return
        src = str(event.src_path)
        if self._is_tracked(src):
            self._buffer.push(FsChangeEvent("created", self._folder.folder_id, self._norm(src)))

    def on_modified(self, event: FileSystemEvent) -> None:
        if event.is_directory:
            return
        src = str(event.src_path)
        if self._is_tracked(src):
            self._buffer.push(FsChangeEvent("modified", self._folder.folder_id, self._norm(src)))

    def on_deleted(self, event: FileSystemEvent) -> None:
        if event.is_directory:
            return
        src = str(event.src_path)
        if self._is_tracked(src):
            self._buffer.push(FsChangeEvent("deleted", self._folder.folder_id, self._norm(src)))

    def on_moved(self, event: FileSystemEvent) -> None:
        if event.is_directory:
            return
        src = str(event.src_path)
        dest = str(event.dest_path)
        src_tracked = self._is_tracked(src)
        dest_tracked = self._is_tracked(dest)
        if src_tracked and dest_tracked:
            self._buffer.push(
                FsChangeEvent("renamed", self._folder.folder_id, self._norm(dest), old_path=self._norm(src))
            )
        elif dest_tracked:
            self._buffer.push(FsChangeEvent("created", self._folder.folder_id, self._norm(dest)))
        elif src_tracked:
            self._buffer.push(FsChangeEvent("deleted", self._folder.folder_id, self._norm(src)))


class WatchdogFolderMonitor:
    """Supervises a single Watchdog Observer watching all enabled tracked folders."""

    def __init__(self, on_batch: BatchCallback, *, debounce_seconds: float = 1.0) -> None:
        self._on_batch = on_batch
        self._debounce_seconds = debounce_seconds
        self._lock = threading.Lock()
        self._observer: Observer | None = None
        self._buffer: _DebouncedEventBuffer | None = None

    def is_running(self) -> bool:
        with self._lock:
            return self._observer is not None and self._observer.is_alive()

    def sync_folders(self, folders: list[TrackedFolder], *, enabled: bool, debounce_seconds: float) -> None:
        """Start, restart, or stop watching to match current tracked folders & settings."""
        self.stop()
        if not enabled:
            return
        active = [f for f in folders if f.is_enabled and Path(f.path).is_dir()]
        if not active:
            return

        with self._lock:
            self._debounce_seconds = debounce_seconds
            buffer = _DebouncedEventBuffer(debounce_seconds, self._on_batch)
            observer = Observer()
            scheduled = 0
            for folder in active:
                try:
                    handler = _FolderEventHandler(folder, buffer)
                    observer.schedule(handler, str(Path(folder.path).resolve()), recursive=True)
                    scheduled += 1
                except Exception:
                    logger.exception("Failed scheduling watchdog for folder", extra={"path": folder.path})
            if scheduled == 0:
                buffer.stop()
                return
            observer.start()
            self._buffer = buffer
            self._observer = observer
            logger.info("Watchdog file monitor started", extra={"folders": scheduled, "debounce_sec": debounce_seconds})

    def stop(self) -> None:
        with self._lock:
            buffer = self._buffer
            observer = self._observer
            self._buffer = None
            self._observer = None
        if buffer is not None:
            buffer.stop()
        if observer is not None:
            try:
                observer.stop()
                observer.join(timeout=3.0)
            except Exception:
                pass
