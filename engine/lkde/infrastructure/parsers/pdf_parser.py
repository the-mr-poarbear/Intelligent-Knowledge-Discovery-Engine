"""Streaming page-by-page PDF parser powered by PyMuPDF."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterator
from pathlib import Path

from lkde.domain.models import ParsedSegment, SourceLocation
from lkde.infrastructure.text.normalize import clean_extracted_text
from lkde.ports.parser import DocumentParseError

# Common scanner watermarks injected as the only text layer on image-only PDFs.
_SCANNER_WATERMARK_RE = re.compile(
    r"^\s*(?:scanned\s+(?:with|by)\s+)?(?:camscanner|tapscanner|adobe\s+scan|genius\s+scan|microsoft\s+lens)\s*$",
    re.IGNORECASE,
)
_PAGE_NUMBER_ONLY_RE = re.compile(r"^\s*(?:page\s*)?\d+(?:\s*(?:/|of)\s*\d+)?\s*$", re.IGNORECASE)
_MIN_PDF_PAGE_CHARS = 15


def _strip_pdf_noise_lines(raw_text: str, repeated_lines: frozenset[str]) -> str:
    """Remove scanner watermarks, lone page numbers, and repeated short headers/footers."""
    kept: list[str] = []
    for line in raw_text.splitlines():
        stripped = line.strip()
        if not stripped:
            kept.append("")
            continue
        if _SCANNER_WATERMARK_RE.match(stripped):
            continue
        if _PAGE_NUMBER_ONLY_RE.match(stripped):
            continue
        if len(stripped) <= 48 and stripped.lower() in repeated_lines:
            continue
        kept.append(line)
    return "\n".join(kept)


class PdfParser:
    @property
    def name(self) -> str:
        return "pymupdf"

    @property
    def supported_extensions(self) -> frozenset[str]:
        return frozenset({".pdf"})

    def iter_segments(self, path: Path) -> Iterator[ParsedSegment]:
        try:
            import pymupdf as fitz
        except ImportError as exc:
            raise DocumentParseError(
                "PARSER_DEPENDENCY_MISSING",
                "PyMuPDF (pymupdf) is not installed in the Python engine environment.",
                retryable=False,
            ) from exc

        try:
            doc = fitz.open(str(path))
        except Exception as exc:
            raise DocumentParseError(
                "PDF_OPEN_FAILED",
                f"Unable to open PDF: {exc}",
                retryable=False,
            ) from exc

        try:
            if doc.is_encrypted:
                raise DocumentParseError(
                    "PDF_ENCRYPTED",
                    "PDF is password-protected or encrypted.",
                    retryable=False,
                )

            page_count = doc.page_count
            meta = doc.metadata or {}
            doc_title = (meta.get("title") or "").strip() or None

            # Lightweight first pass on multi-page PDFs to detect repeated short header/footer lines.
            repeated_lines: frozenset[str] = frozenset()
            if page_count >= 3:
                sample_count = min(page_count, 20)
                line_doc_freq: Counter[str] = Counter()
                for idx in range(sample_count):
                    page = doc.load_page(idx)
                    try:
                        raw = page.get_text("text")
                    finally:
                        del page
                    unique_short = {
                        ln.strip().lower()
                        for ln in raw.splitlines()
                        if 0 < len(ln.strip()) <= 48
                    }
                    line_doc_freq.update(unique_short)
                threshold = max(3, int(sample_count * 0.6))
                repeated_lines = frozenset(
                    ln for ln, count in line_doc_freq.items() if count >= threshold
                )

            for page_index in range(page_count):
                page = doc.load_page(page_index)
                try:
                    # Do NOT pass sort=True: LTR coordinate sorting breaks word order in RTL (Persian/Arabic) PDFs.
                    raw_text = page.get_text("text")
                finally:
                    # Free page resources promptly for large PDFs.
                    del page
                filtered = _strip_pdf_noise_lines(raw_text, repeated_lines)
                cleaned = clean_extracted_text(filtered)
                # Skip empty or watermark-remnant pages so image-only PDFs become empty_text.
                if len(cleaned) < _MIN_PDF_PAGE_CHARS:
                    continue
                yield ParsedSegment(
                    text=cleaned,
                    location=SourceLocation(type="pdf_page", page=page_index + 1),
                    metadata={
                        "parser": self.name,
                        "page_count": page_count,
                        **({"doc_title": doc_title} if doc_title else {}),
                    },
                )
        except DocumentParseError:
            raise
        except Exception as exc:
            raise DocumentParseError(
                "PDF_PARSE_FAILED",
                f"Failed extracting text from PDF: {exc}",
                retryable=False,
            ) from exc
        finally:
            doc.close()
