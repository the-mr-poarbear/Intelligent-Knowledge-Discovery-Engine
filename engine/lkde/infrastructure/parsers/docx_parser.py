"""DOCX parser preserving paragraph order, headings, and table text."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

from lkde.domain.models import ParsedSegment, SourceLocation
from lkde.infrastructure.text.normalize import clean_extracted_text
from lkde.ports.parser import DocumentParseError


class DocxParser:
    @property
    def name(self) -> str:
        return "python-docx"

    @property
    def supported_extensions(self) -> frozenset[str]:
        return frozenset({".docx"})

    def iter_segments(self, path: Path) -> Iterator[ParsedSegment]:
        try:
            from docx import Document
        except ImportError as exc:
            raise DocumentParseError(
                "PARSER_DEPENDENCY_MISSING",
                "python-docx is not installed in the Python engine environment.",
                retryable=False,
            ) from exc

        try:
            doc = Document(str(path))
        except Exception as exc:
            raise DocumentParseError(
                "DOCX_OPEN_FAILED",
                f"Unable to open DOCX document: {exc}",
                retryable=False,
            ) from exc

        doc_title = (doc.core_properties.title or "").strip() or None
        heading_stack: list[tuple[int, str]] = []
        buffer: list[str] = []
        para_start = 1
        para_idx = 0

        def _flush(end_idx: int) -> ParsedSegment | None:
            nonlocal buffer
            if not buffer:
                return None
            text = clean_extracted_text("\n\n".join(buffer))
            buffer = []
            if not text:
                return None
            return ParsedSegment(
                text=text,
                location=SourceLocation(
                    type="docx_paragraph",
                    heading_path=tuple(h for _, h in heading_stack),
                    para_start=para_start,
                    para_end=end_idx,
                ),
                metadata={
                    "parser": self.name,
                    **({"doc_title": doc_title} if doc_title else {}),
                },
            )

        for paragraph in doc.paragraphs:
            para_idx += 1
            raw = (paragraph.text or "").strip()
            if not raw:
                continue

            style_name = (paragraph.style.name if paragraph.style else "") or ""
            if style_name.lower().startswith("heading"):
                seg = _flush(para_idx - 1)
                if seg is not None:
                    yield seg
                level = _parse_heading_level(style_name)
                while heading_stack and heading_stack[-1][0] >= level:
                    heading_stack.pop()
                heading_stack.append((level, raw))
                para_start = para_idx
                buffer.append(raw)
                continue

            if not buffer:
                para_start = para_idx
            buffer.append(raw)

        # Include tables after paragraph body so tabular content stays searchable.
        for table in doc.tables:
            for row in table.rows:
                cells = [c.text.strip().replace("\n", " ") for c in row.cells]
                line = " | ".join(c for c in cells if c)
                if line:
                    para_idx += 1
                    if not buffer:
                        para_start = para_idx
                    buffer.append(line)

        tail = _flush(para_idx)
        if tail is not None:
            yield tail


def _parse_heading_level(style_name: str) -> int:
    for token in style_name.split():
        if token.isdigit():
            return max(1, min(int(token), 6))
    return 1
