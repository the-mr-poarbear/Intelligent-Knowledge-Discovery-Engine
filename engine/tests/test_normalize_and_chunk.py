"""Unit tests for text cleaning, multilingual normalization, and chunking."""

from __future__ import annotations

from lkde.domain.models import ParsedSegment, SourceLocation
from lkde.infrastructure.chunking.recursive import RecursiveStructureChunker
from lkde.infrastructure.text.normalize import clean_extracted_text, normalize_for_index


def test_clean_and_normalize_persian_arabic_variants() -> None:
    raw = "سلام\r\n\r\n\r\n\x00كتاب\u200c\u200cهاي   مي\u200cخوانيم  "
    cleaned = clean_extracted_text(raw)
    assert "\x00" not in cleaned
    assert "\r" not in cleaned
    assert "\n\n\n" not in cleaned

    norm = normalize_for_index(cleaned)
    assert "کتاب" in norm
    assert "های" in norm
    assert "\u200c\u200c" not in norm
    assert "\u200c" in norm  # Single ZWNJ preserved


def test_recursive_chunker_preserves_page_boundaries_and_overlap() -> None:
    seg1 = ParsedSegment(
        text="Alpha sentence one. " * 25,
        location=SourceLocation(type="pdf_page", page=1),
        metadata={"parser": "pymupdf"},
    )
    seg2 = ParsedSegment(
        text="Beta paragraph content on page two.",
        location=SourceLocation(type="pdf_page", page=2),
        metadata={"parser": "pymupdf"},
    )
    chunker = RecursiveStructureChunker()
    chunks = list(chunker.chunk([seg1, seg2], chunk_size=220, chunk_overlap=40))

    assert len(chunks) >= 3
    page1_chunks = [c for c in chunks if c.location.page == 1]
    page2_chunks = [c for c in chunks if c.location.page == 2]
    assert len(page1_chunks) >= 2
    assert len(page2_chunks) == 1
    assert "Beta paragraph" in page2_chunks[0].text
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))
    assert all(c.text_hash and c.char_count == len(c.text) for c in chunks)
