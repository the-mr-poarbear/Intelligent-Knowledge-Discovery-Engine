"""Streaming page-by-page PDF parser powered by PyMuPDF."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

from lkde.domain.models import ParsedSegment, SourceLocation
from lkde.infrastructure.text.normalize import clean_extracted_text
from lkde.ports.parser import DocumentParseError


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

            for page_index in range(page_count):
                page = doc.load_page(page_index)
                try:
                    raw_text = page.get_text("text", sort=True)
                finally:
                    # Free page resources promptly for large PDFs.
                    del page
                cleaned = clean_extracted_text(raw_text)
                if not cleaned:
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
