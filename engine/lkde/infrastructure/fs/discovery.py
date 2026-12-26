"""Streaming file discovery and metadata/hash extraction."""

from __future__ import annotations

import hashlib
import os
import re
from dataclasses import dataclass
from fnmatch import fnmatch
from pathlib import Path

from lkde.domain.models import TrackedFolder

HASH_CHUNK_BYTES = 1024 * 1024  # 1 MiB streaming buffer


@dataclass(frozen=True, slots=True)
class DiscoveredFile:
    path: str
    path_key: str
    file_ext: str
    file_size: int
    mtime_ns: int
    os_file_id: str | None


def compute_sha256(path: Path, *, chunk_size: int = HASH_CHUNK_BYTES) -> str:
    """Compute SHA-256 digest without loading the entire file into memory."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            buf = fh.read(chunk_size)
            if not buf:
                break
            digest.update(buf)
    return digest.hexdigest()


def _matches_any_glob(rel_posix: str, filename: str, globs: tuple[str, ...]) -> bool:
    rel_lower = rel_posix.lower()
    name_lower = filename.lower()
    for raw_pattern in globs:
        pattern = raw_pattern.strip().replace("\\", "/").lower()
        if not pattern:
            continue
        if pattern.startswith("**/") and fnmatch(name_lower, pattern[3:]):
            return True
        if fnmatch(rel_lower, pattern):
            return True
        # Match directory segment globs like **/node_modules/**
        regex = _glob_to_regex(pattern)
        if re.search(regex, rel_lower):
            return True
    return False


def _glob_to_regex(pattern: str) -> str:
    escaped = re.escape(pattern)
    escaped = escaped.replace(r"\*\*/", "(?:.*/)?")
    escaped = escaped.replace(r"\*\*", ".*")
    escaped = escaped.replace(r"\*", "[^/]*")
    escaped = escaped.replace(r"\?", ".")
    return f"^{escaped}$"


def _os_file_id(st: os.stat_result) -> str | None:
    ino = getattr(st, "st_ino", 0)
    dev = getattr(st, "st_dev", 0)
    if ino:
        return f"{dev}:{ino}"
    return None


def discover_folder_files(folder: TrackedFolder) -> list[DiscoveredFile]:
    """Walk a tracked folder and return files matching extensions and exclusion rules."""
    root = Path(folder.path)
    if not root.exists() or not root.is_dir():
        raise FileNotFoundError(f"Tracked folder does not exist: {folder.path}")

    allowed_exts = {e.lower() for e in folder.extensions}
    max_bytes = folder.options.max_file_size_mb * 1024 * 1024
    discovered: list[DiscoveredFile] = []

    for dirpath, dirnames, filenames in os.walk(
        root, followlinks=folder.options.follow_symlinks
    ):
        current_dir = Path(dirpath)
        # Prune excluded directories early so we never crawl huge node_modules/.git trees.
        kept_dirs: list[str] = []
        for d in dirnames:
            rel_dir = (current_dir / d).relative_to(root).as_posix() + "/"
            if not _matches_any_glob(rel_dir, d, folder.exclude_globs):
                kept_dirs.append(d)
        dirnames[:] = kept_dirs

        for fname in filenames:
            # Skip Office lock files / temp markers defensively even if user cleared globs.
            if fname.startswith("~$"):
                continue
            fpath = current_dir / fname
            ext = fpath.suffix.lower()
            if ext not in allowed_exts:
                continue
            rel_posix = fpath.relative_to(root).as_posix()
            if _matches_any_glob(rel_posix, fname, folder.exclude_globs):
                continue

            try:
                st = fpath.stat()
            except OSError:
                continue
            if not os.path.isfile(fpath) or st.st_size > max_bytes:
                continue

            resolved = str(fpath.resolve())
            discovered.append(
                DiscoveredFile(
                    path=resolved,
                    path_key=resolved.lower(),
                    file_ext=ext,
                    file_size=int(st.st_size),
                    mtime_ns=int(st.st_mtime_ns),
                    os_file_id=_os_file_id(st),
                )
            )

    discovered.sort(key=lambda item: item.path_key)
    return discovered
