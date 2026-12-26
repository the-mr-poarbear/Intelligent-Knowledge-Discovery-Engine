"""Core domain value objects and entities."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any


class DocumentStatus(StrEnum):
    PENDING = "pending"
    INDEXING = "indexing"
    INDEXED = "indexed"
    FAILED = "failed"
    MODIFIED = "modified"
    DELETED = "deleted"
    EXCLUDED = "excluded"
    EMPTY_TEXT = "empty_text"


class JobStatus(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    PAUSED = "paused"
    COMPLETED = "completed"
    CANCELLED = "cancelled"
    FAILED = "failed"
    INTERRUPTED = "interrupted"


class JobType(StrEnum):
    FULL_SCAN = "full_scan"
    INCREMENTAL = "incremental"
    RETRY_FAILED = "retry_failed"
    REBUILD_VECTORS = "rebuild_vectors"


class ChangeType(StrEnum):
    NEW = "new"
    MODIFIED = "modified"
    RENAMED = "renamed"
    DELETED = "deleted"
    EXCLUDED = "excluded"
    UNCHANGED = "unchanged"


@dataclass(frozen=True, slots=True)
class EnginePaths:
    root: Path
    db_dir: Path
    qdrant_dir: Path
    models_dir: Path
    logs_dir: Path

    @property
    def sqlite_path(self) -> Path:
        return self.db_dir / "lkde.sqlite"

    @property
    def log_path(self) -> Path:
        return self.logs_dir / "engine.log"

    def ensure_exists(self) -> None:
        for directory in (
            self.root,
            self.db_dir,
            self.qdrant_dir,
            self.models_dir,
            self.logs_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)

    def to_dict(self) -> dict[str, str]:
        return {
            "root": str(self.root),
            "db_dir": str(self.db_dir),
            "qdrant_dir": str(self.qdrant_dir),
            "models_dir": str(self.models_dir),
            "logs_dir": str(self.logs_dir),
            "sqlite_path": str(self.sqlite_path),
            "log_path": str(self.log_path),
        }


@dataclass(frozen=True, slots=True)
class StorageUsage:
    sqlite_bytes: int
    qdrant_bytes: int
    models_bytes: int
    logs_bytes: int

    @property
    def total_bytes(self) -> int:
        return self.sqlite_bytes + self.qdrant_bytes + self.models_bytes + self.logs_bytes

    def to_dict(self) -> dict[str, int]:
        data = asdict(self)
        data["total_bytes"] = self.total_bytes
        return data


@dataclass(frozen=True, slots=True)
class ModelStatus:
    model_id: str
    library: str
    local_dir: str
    is_cached: bool
    is_loaded: bool
    device: str
    offline_only: bool
    size_bytes: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class FolderOptions:
    max_file_size_mb: int = 100
    follow_symlinks: bool = False
    chunk_size: int = 1000
    chunk_overlap: int = 180

    @classmethod
    def from_dict(cls, raw: dict[str, Any] | None) -> FolderOptions:
        if not raw:
            return cls()
        return cls(
            max_file_size_mb=max(1, min(int(raw.get("max_file_size_mb", 100)), 2048)),
            follow_symlinks=bool(raw.get("follow_symlinks", False)),
            chunk_size=max(200, min(int(raw.get("chunk_size", 1000)), 8000)),
            chunk_overlap=max(0, min(int(raw.get("chunk_overlap", 180)), 2000)),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class TrackedFolder:
    folder_id: str
    path: str
    path_key: str
    display_name: str
    extensions: tuple[str, ...]
    exclude_globs: tuple[str, ...]
    options: FolderOptions
    is_enabled: bool
    last_scan_at: str | None
    created_at: str
    updated_at: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "folder_id": self.folder_id,
            "path": self.path,
            "display_name": self.display_name,
            "extensions": list(self.extensions),
            "exclude_globs": list(self.exclude_globs),
            "options": self.options.to_dict(),
            "is_enabled": self.is_enabled,
            "last_scan_at": self.last_scan_at,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }


@dataclass(frozen=True, slots=True)
class SourceLocation:
    """Structured pointer back to the original page, heading, paragraph, or line range."""

    type: str
    page: int | None = None
    heading_path: tuple[str, ...] = ()
    line_start: int | None = None
    line_end: int | None = None
    para_start: int | None = None
    para_end: int | None = None
    char_start: int | None = None
    char_end: int | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"type": self.type}
        if self.page is not None:
            out["page"] = self.page
        if self.heading_path:
            out["heading_path"] = list(self.heading_path)
        if self.line_start is not None:
            out["line_start"] = self.line_start
        if self.line_end is not None:
            out["line_end"] = self.line_end
        if self.para_start is not None:
            out["para_start"] = self.para_start
        if self.para_end is not None:
            out["para_end"] = self.para_end
        if self.char_start is not None:
            out["char_start"] = self.char_start
        if self.char_end is not None:
            out["char_end"] = self.char_end
        return out


@dataclass(frozen=True, slots=True)
class ParsedSegment:
    """A single streamed text unit yielded by a DocumentParser."""

    text: str
    location: SourceLocation
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class ChunkDraft:
    """Chunk produced by a Chunker before assigning persistent document version IDs."""

    chunk_index: int
    text: str
    normalized_text: str
    text_hash: str
    token_count: int
    char_count: int
    location: SourceLocation
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class DocumentRecord:
    document_id: str
    folder_id: str
    path: str
    path_key: str
    filename: str
    file_ext: str
    file_size: int
    mtime_ns: int
    os_file_id: str | None
    content_hash: str | None
    title: str | None
    page_count: int | None
    status: str
    active_version: int
    chunk_count: int
    parser_name: str | None
    embedding_profile: str | None
    error_code: str | None
    error_message: str | None
    retry_count: int
    last_seen_at: str
    indexed_at: str | None
    deleted_at: str | None
    created_at: str
    updated_at: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
