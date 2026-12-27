"""Streaming page-by-page PDF parser powered by PyMuPDF."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterator
from pathlib import Path

from lkde.domain.models import ParsedSegment, SourceLocation
from lkde.infrastructure.text.normalize import clean_extracted_text
from lkde.infrastructure.text.rtl import (
    fix_visually_reversed_text,
    is_garbled_persian_text,
    is_visually_reversed_persian,
)
from lkde.ports.parser import DocumentParseError

# Common scanner watermarks injected as the only text layer on image-only PDFs.
_SCANNER_WATERMARK_RE = re.compile(
    r"^\s*(?:scanned\s+(?:with|by)\s+)?(?:camscanner|tapscanner|adobe\s+scan|genius\s+scan|microsoft\s+lens)\s*$",
    re.IGNORECASE,
)
_PAGE_NUMBER_ONLY_RE = re.compile(r"^\s*(?:page\s*)?\d+(?:\s*(?:/|of)\s*\d+)?\s*$", re.IGNORECASE)
_DIGITS_RE = re.compile(r"\d+")
_MIN_PDF_PAGE_CHARS = 25


def _footer_signature(line: str) -> str:
    """Normalize digits to '#' so footers like 'Book Title 10.56 ©Author' deduplicate."""
    return _DIGITS_RE.sub("#", line.strip().lower())


def _strip_pdf_noise_lines(raw_text: str, repeated_sigs: frozenset[str]) -> str:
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
        if len(stripped) <= 96 and _footer_signature(stripped) in repeated_sigs:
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

    def iter_segments(
        self, path: Path, *, skip_encoding_check: bool = False
    ) -> Iterator[ParsedSegment]:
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

            # Lightweight first pass on multi-page PDFs to detect repeated margin headers/footers
            # (digit-normalized) and visually-reversed Persian text.
            repeated_sigs: frozenset[str] = frozenset()
            sample_texts: list[str] = []
            sample_count = min(page_count, 20)
            if page_count >= 3:
                line_doc_freq: Counter[str] = Counter()
                for idx in range(sample_count):
                    page = doc.load_page(idx)
                    try:
                        height = float(page.rect.height) or 1.0
                        top_cut = height * 0.10
                        bottom_cut = height * 0.88
                        blocks = page.get_text("blocks")
                        if idx < 5:
                            sample_texts.append(page.get_text("text"))
                    finally:
                        del page
                    unique_margin: set[str] = set()
                    for blk in blocks:
                        # blk = (x0, y0, x1, y1, text, block_no, block_type)
                        if len(blk) < 7 or blk[6] != 0:
                            continue
                        y0, y1, btext = float(blk[1]), float(blk[3]), str(blk[4])
                        if y1 <= top_cut or y0 >= bottom_cut:
                            for ln in btext.splitlines():
                                s = ln.strip()
                                if 0 < len(s) <= 96:
                                    unique_margin.add(_footer_signature(s))
                    line_doc_freq.update(unique_margin)
                threshold = max(3, int(sample_count * 0.6))
                repeated_sigs = frozenset(
                    sig for sig, count in line_doc_freq.items() if count >= threshold
                )
            else:
                for idx in range(min(page_count, 3)):
                    page = doc.load_page(idx)
                    try:
                        sample_texts.append(page.get_text("text"))
                    finally:
                        del page

            joined_sample = "\n".join(sample_texts)
            doc_is_reversed_rtl = is_visually_reversed_persian(joined_sample)
            check_text = (
                fix_visually_reversed_text(joined_sample) if doc_is_reversed_rtl else joined_sample
            )
            if not skip_encoding_check and is_garbled_persian_text(check_text):
                raise DocumentParseError(
                    "CORRUPTED_TEXT_ENCODING",
                    "PDF text layer appears garbled (broken font ToUnicode encoding). "
                    "Re-export the PDF or wait for OCR support.",
                    retryable=False,
                )

            for page_index in range(page_count):
                page = doc.load_page(page_index)
                try:
                    # Do NOT pass sort=True: LTR coordinate sorting breaks word order in RTL (Persian/Arabic) PDFs.
                    raw_text = page.get_text("text")
                finally:
                    # Free page resources promptly for large PDFs.
                    del page
                filtered = _strip_pdf_noise_lines(raw_text, repeated_sigs)
                if doc_is_reversed_rtl:
                    filtered = fix_visually_reversed_text(filtered)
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
