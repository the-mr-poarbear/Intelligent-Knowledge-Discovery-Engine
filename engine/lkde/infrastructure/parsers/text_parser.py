"""Plain text parser with automatic encoding detection (UTF-8 / Windows-125x / etc.)."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

from lkde.domain.models import ParsedSegment, SourceLocation
from lkde.infrastructure.text.normalize import clean_extracted_text
from lkde.ports.parser import DocumentParseError

_SECTION_LINES = 120


def read_text_with_encoding_detection(path: Path) -> str:
    try:
        raw = path.read_bytes()
    except PermissionError as exc:
        raise DocumentParseError(
            "ACCESS_DENIED",
            f"Permission denied reading file: {exc}",
            retryable=True,
        ) from exc
    except OSError as exc:
        raise DocumentParseError(
            "FILE_READ_FAILED",
            f"Failed reading file: {exc}",
            retryable=True,
        ) from exc

    if not raw:
        return ""

    # Fast path for UTF-8 (covers the vast majority of modern files).
    for encoding in ("utf-8-sig", "utf-8"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue

    try:
        from charset_normalizer import from_bytes

        best = from_bytes(raw[: min(len(raw), 1024 * 256)]).best()
        if best is not None and best.encoding:
            return raw.decode(best.encoding, errors="replace")
    except Exception:
        pass

    return raw.decode("utf-8", errors="replace")


class PlainTextParser:
    @property
    def name(self) -> str:
        return "text"

    @property
    def supported_extensions(self) -> frozenset[str]:
        return frozenset({".txt", ".log", ".csv", ".rst"})

    def iter_segments(self, path: Path) -> Iterator[ParsedSegment]:
        content = read_text_with_encoding_detection(path)
        if not content.strip():
            return

        lines = content.splitlines()
        for start in range(0, len(lines), _SECTION_LINES):
            batch = lines[start : start + _SECTION_LINES]
            text = clean_extracted_text("\n".join(batch))
            if not text:
                continue
            yield ParsedSegment(
                text=text,
                location=SourceLocation(
                    type="text_lines",
                    line_start=start + 1,
                    line_end=start + len(batch),
                ),
                metadata={"parser": self.name},
            )
