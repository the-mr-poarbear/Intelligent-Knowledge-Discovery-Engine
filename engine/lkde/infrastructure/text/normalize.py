"""Text cleaning and light multilingual normalization (Persian/Arabic-aware)."""

from __future__ import annotations

import re
import unicodedata

_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_MULTI_SPACE_RE = re.compile(r"[ \t\f\v]+")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")

# Standardize Arabic presentation variants to Persian canonical forms for cleaner BM25 matching.
_CHAR_TRANS = str.maketrans(
    {
        "\u064a": "\u06cc",  # Arabic Yeh ي -> Persian Yeh ی
        "\u0649": "\u06cc",  # Alef Maksura ى -> Persian Yeh ی
        "\u0643": "\u06a9",  # Arabic Kaf ك -> Persian Kaf ک
        "\u06c0": "\u0647",  # Heh with Yeh above -> Heh
        "\u00a0": " ",       # NBSP -> space
        "\ufeff": "",        # BOM
    }
)


def clean_extracted_text(raw: str) -> str:
    """Clean extraction artifacts while preserving paragraph structure and ZWNJ."""
    if not raw:
        return ""
    text = raw.replace("\r\n", "\n").replace("\r", "\n")
    text = _CONTROL_CHARS_RE.sub("", text)
    text = text.replace("\ufeff", "")
    text = "\n".join(_MULTI_SPACE_RE.sub(" ", line).rstrip() for line in text.split("\n"))
    text = _MULTI_NEWLINE_RE.sub("\n\n", text)
    return text.strip()


def normalize_for_index(text: str) -> str:
    """Light Unicode normalization for consistent BM25 / FTS5 keyword indexing."""
    if not text:
        return ""
    normalized = unicodedata.normalize("NFKC", text)
    normalized = normalized.translate(_CHAR_TRANS)
    # Collapse ZWNJ runs (keep single ZWNJ) and normalize whitespace.
    normalized = re.sub(r"\u200c+", "\u200c", normalized)
    normalized = _MULTI_SPACE_RE.sub(" ", normalized)
    return normalized.strip()


def estimate_token_count(text: str) -> int:
    """Fast dependency-free token count estimate (~4 chars per token for Latin, ~1.5x for CJK/RTL)."""
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)
