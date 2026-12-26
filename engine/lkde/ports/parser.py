"""Document parser protocol (extension point for future formats, e.g., OCR)."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Protocol

from lkde.domain.models import ParsedSegment


class DocumentParseError(Exception):
    """Raised when a document cannot be parsed."""

    def __init__(self, code: str, message: str, *, retryable: bool = False) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.retryable = retryable


class DocumentParser(Protocol):
    """Extracts text segments sequentially from a file without loading whole corpora."""

    @property
    def name(self) -> str: ...

    @property
    def supported_extensions(self) -> frozenset[str]: ...

    def iter_segments(self, path: Path) -> Iterator[ParsedSegment]:
        """Yield ParsedSegment objects in reading order."""
        ...
