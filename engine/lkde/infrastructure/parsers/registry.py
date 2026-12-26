"""Registry mapping file extensions to DocumentParser implementations."""

from __future__ import annotations

from pathlib import Path

from lkde.ports.parser import DocumentParseError, DocumentParser


class ParserRegistry:
    """Extension-based registry allowing new parsers (e.g., future OCR) to plug in."""

    def __init__(self) -> None:
        self._by_ext: dict[str, DocumentParser] = {}

    def register(self, parser: DocumentParser) -> None:
        for ext in parser.supported_extensions:
            normalized = ext.lower() if ext.startswith(".") else f".{ext.lower()}"
            self._by_ext[normalized] = parser

    def get_for_path(self, path: Path) -> DocumentParser:
        ext = path.suffix.lower()
        parser = self._by_ext.get(ext)
        if parser is None:
            raise DocumentParseError(
                "UNSUPPORTED_FORMAT",
                f"No parser registered for file extension '{ext}'.",
                retryable=False,
            )
        return parser

    def supported_extensions(self) -> tuple[str, ...]:
        return tuple(sorted(self._by_ext.keys()))


def build_default_parser_registry() -> ParserRegistry:
    from lkde.infrastructure.parsers.docx_parser import DocxParser
    from lkde.infrastructure.parsers.markdown_parser import MarkdownParser
    from lkde.infrastructure.parsers.pdf_parser import PdfParser
    from lkde.infrastructure.parsers.text_parser import PlainTextParser

    registry = ParserRegistry()
    registry.register(PdfParser())
    registry.register(DocxParser())
    registry.register(MarkdownParser())
    registry.register(PlainTextParser())
    return registry
