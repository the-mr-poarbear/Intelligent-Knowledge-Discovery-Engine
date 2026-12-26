"""Heading-aware Markdown parser preserving heading paths and line numbers."""

from __future__ import annotations

import re
from collections.abc import Iterator
from pathlib import Path

from lkde.domain.models import ParsedSegment, SourceLocation
from lkde.infrastructure.parsers.text_parser import read_text_with_encoding_detection
from lkde.infrastructure.text.normalize import clean_extracted_text

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")


class MarkdownParser:
    @property
    def name(self) -> str:
        return "markdown"

    @property
    def supported_extensions(self) -> frozenset[str]:
        return frozenset({".md", ".markdown"})

    def iter_segments(self, path: Path) -> Iterator[ParsedSegment]:
        content = read_text_with_encoding_detection(path)
        lines = content.splitlines()
        if not lines:
            return

        heading_stack: list[tuple[int, str]] = []
        buffer: list[str] = []
        start_line = 1
        in_code_fence = False

        def _flush(end_line: int) -> ParsedSegment | None:
            nonlocal buffer
            if not buffer:
                return None
            text = clean_extracted_text("\n".join(buffer))
            buffer = []
            if not text:
                return None
            return ParsedSegment(
                text=text,
                location=SourceLocation(
                    type="heading",
                    heading_path=tuple(h for _, h in heading_stack),
                    line_start=start_line,
                    line_end=max(start_line, end_line),
                ),
                metadata={"parser": self.name},
            )

        for idx, line in enumerate(lines, start=1):
            stripped = line.strip()
            if stripped.startswith("```") or stripped.startswith("~~~"):
                in_code_fence = not in_code_fence

            if not in_code_fence:
                match = _HEADING_RE.match(line)
                if match:
                    seg = _flush(idx - 1)
                    if seg is not None:
                        yield seg
                    level = len(match.group(1))
                    heading_text = match.group(2).strip()
                    while heading_stack and heading_stack[-1][0] >= level:
                        heading_stack.pop()
                    heading_stack.append((level, heading_text))
                    start_line = idx
                    buffer.append(line)
                    continue

            if not buffer:
                start_line = idx
            buffer.append(line)

        tail = _flush(len(lines))
        if tail is not None:
            yield tail
