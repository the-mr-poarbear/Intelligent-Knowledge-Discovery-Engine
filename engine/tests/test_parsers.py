"""Tests for PDF (PyMuPDF), DOCX (python-docx), Markdown, and TXT parsers."""

from __future__ import annotations

from pathlib import Path

import pymupdf as fitz
import pytest
from docx import Document

from lkde.infrastructure.parsers.registry import build_default_parser_registry
from lkde.ports.parser import DocumentParseError


def test_pdf_parser_extracts_pages_and_metadata(tmp_path: Path) -> None:
    pdf_path = tmp_path / "sample.pdf"
    doc = fitz.open()
    doc.set_metadata({"title": "Battery Thermal Report"})
    p1 = doc.new_page()
    p1.insert_text((72, 72), "Thermal runaway starts with separator failure.")
    p2 = doc.new_page()
    p2.insert_text((72, 72), "Cooling plates stabilize cell temperatures.")
    doc.save(str(pdf_path))
    doc.close()

    parser = build_default_parser_registry().get_for_path(pdf_path)
    segments = list(parser.iter_segments(pdf_path))
    assert len(segments) == 2
    assert segments[0].location.type == "pdf_page"
    assert segments[0].location.page == 1
    assert "separator failure" in segments[0].text
    assert segments[0].metadata["doc_title"] == "Battery Thermal Report"
    assert segments[0].metadata["page_count"] == 2
    assert segments[1].location.page == 2


def test_pdf_parser_rejects_corrupt_file(tmp_path: Path) -> None:
    bad_pdf = tmp_path / "corrupt.pdf"
    bad_pdf.write_bytes(b"not a real pdf binary")
    parser = build_default_parser_registry().get_for_path(bad_pdf)
    with pytest.raises(DocumentParseError) as exc_info:
        list(parser.iter_segments(bad_pdf))
    assert exc_info.value.code == "PDF_OPEN_FAILED"


def test_docx_parser_extracts_headings_paragraphs_and_tables(tmp_path: Path) -> None:
    docx_path = tmp_path / "notes.docx"
    doc = Document()
    doc.core_properties.title = "Architecture Notes"
    doc.add_heading("Storage Layer", level=1)
    doc.add_paragraph("SQLite acts as the single source of truth.")
    table = doc.add_table(rows=1, cols=2)
    table.cell(0, 0).text = "Qdrant"
    table.cell(0, 1).text = "Vector index"
    doc.save(str(docx_path))

    parser = build_default_parser_registry().get_for_path(docx_path)
    segments = list(parser.iter_segments(docx_path))
    assert segments
    combined = "\n".join(s.text for s in segments)
    assert "SQLite acts as the single source of truth." in combined
    assert "Qdrant | Vector index" in combined
    assert segments[0].location.heading_path == ("Storage Layer",)


def test_markdown_parser_tracks_heading_stack_and_ignores_code_fences(tmp_path: Path) -> None:
    md_path = tmp_path / "guide.md"
    md_path.write_text(
        "# Top\n\nIntro line.\n\n## Setup\n\n```bash\n# not a heading\necho hi\n```\n\nBody text.\n",
        encoding="utf-8",
    )
    parser = build_default_parser_registry().get_for_path(md_path)
    segments = list(parser.iter_segments(md_path))
    assert len(segments) == 2
    assert segments[0].location.heading_path == ("Top",)
    assert segments[1].location.heading_path == ("Top", "Setup")
    assert "# not a heading" in segments[1].text


def test_text_parser_handles_non_utf8_encoding(tmp_path: Path) -> None:
    txt_path = tmp_path / "legacy.txt"
    txt_path.write_bytes("Café summary — thermal notes.".encode("cp1252"))
    parser = build_default_parser_registry().get_for_path(txt_path)
    segments = list(parser.iter_segments(txt_path))
    assert len(segments) == 1
    assert "thermal notes" in segments[0].text
