"""Windows-aware runtime data directory resolution."""

from __future__ import annotations

import os
import sys
from pathlib import Path

from lkde.domain.models import EnginePaths

APP_DIR_NAME = "LocalKnowledgeDiscoveryEngine"


def resolve_engine_paths(data_dir: str | Path | None = None) -> EnginePaths:
    """Resolve local persistence directories without touching global folders."""
    if data_dir is not None and str(data_dir).strip():
        root = Path(data_dir).expanduser().resolve()
    elif sys.platform == "win32":
        local_app_data = os.environ.get("LOCALAPPDATA")
        if local_app_data:
            root = Path(local_app_data) / APP_DIR_NAME
        else:
            root = Path.home() / "AppData" / "Local" / APP_DIR_NAME
    elif sys.platform == "darwin":
        root = Path.home() / "Library" / "Application Support" / APP_DIR_NAME
    else:
        xdg_data = os.environ.get("XDG_DATA_HOME")
        root = (
            Path(xdg_data) / APP_DIR_NAME
            if xdg_data
            else Path.home() / ".local" / "share" / APP_DIR_NAME
        )

    return EnginePaths(
        root=root,
        db_dir=root / "db",
        qdrant_dir=root / "qdrant",
        models_dir=root / "models",
        logs_dir=root / "logs",
    )


def directory_size_bytes(path: Path) -> int:
    """Return total byte size of regular files inside path (0 if missing)."""
    if not path.exists():
        return 0
    total = 0
    for root, _dirs, files in os.walk(path):
        for name in files:
            try:
                total += os.path.getsize(os.path.join(root, name))
            except OSError:
                continue
    return total
