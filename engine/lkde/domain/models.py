"""Core domain value objects for Phase 1 runtime state."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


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
