"""Detect and repair visually-reversed (LTR-stored) Persian/Arabic text extracted from PDFs."""

from __future__ import annotations

import re

# High-frequency Persian function words in logical order (normalized Yeh/Kaf).
_LOGICAL_FA_WORDS = frozenset(
    {
        "در",
        "به",
        "از",
        "که",
        "این",
        "است",
        "را",
        "با",
        "های",
        "می",
        "برای",
        "شود",
        "کرد",
        "یک",
        "آن",
        "نیز",
        "دارد",
        "کنید",
        "باید",
        "تا",
        "یا",
        "بر",
        "روی",
        "شود",
        "شد",
        "باشد",
        "هست",
        "صورت",
        "خدا",
        "نام",
        "تمرین",
        "سؤال",
        "احتمال",
    }
)
# Reversed character forms of the most diagnostic Persian stopwords.
_REVERSED_FA_WORDS = frozenset(
    w[::-1]
    for w in (
        "در",
        "به",
        "از",
        "که",
        "این",
        "است",
        "را",
        "با",
        "های",
        "برای",
        "شود",
        "کرد",
        "یک",
        "آن",
        "نیز",
        "دارد",
        "کنید",
        "باید",
        "باشد",
        "صورت",
        "خدا",
        "نام",
        "تمرین",
        "سؤال",
        "احتمال",
    )
)

_FA_CHAR_RE = re.compile(r"[\u0600-\u06FF\uFB50-\uFDFF\uFE70-\uFEFF]")
_WORD_RE = re.compile(r"[\u0600-\u06FF\u200c\uFB50-\uFDFF\uFE70-\uFEFF]+")
# Matches either a run of RTL chars, a run of LTR word/math/number chars, or single punctuation/whitespace.
_TOKEN_SPLIT_RE = re.compile(
    r"[\u0600-\u06FF\u200c\uFB50-\uFDFF\uFE70-\uFEFF]+"
    r"|[A-Za-z0-9_.\-+/*=<>|%@:#]+"
    r"|\s+"
    r"|."
)
_BRACKET_MIRROR = str.maketrans("()[]{}«»<>", ")(][}{»«><")


def _normalize_yeh_kaf(word: str) -> str:
    return word.replace("\u064a", "\u06cc").replace("\u0649", "\u06cc").replace("\u0643", "\u06a9")


def is_visually_reversed_persian(text: str) -> bool:
    """
    Return True when Persian/Arabic text appears stored in visual LTR order.

    Compares stopword frequency in forward vs reversed form so normal logical
    Persian PDFs are never altered.
    """
    if not text or not _FA_CHAR_RE.search(text):
        return False
    words = [_normalize_yeh_kaf(w) for w in _WORD_RE.findall(text)]
    if len(words) < 3:
        return False
    forward_hits = sum(1 for w in words if w in _LOGICAL_FA_WORDS)
    reversed_hits = sum(1 for w in words if w in _REVERSED_FA_WORDS)
    return reversed_hits >= 3 and reversed_hits > forward_hits * 2


def fix_visually_reversed_line(line: str) -> str:
    """Convert a single visually-reversed RTL line back to logical reading order."""
    if not line or not _FA_CHAR_RE.search(line):
        return line
    tokens = _TOKEN_SPLIT_RE.findall(line)
    # Reverse token order, reverse characters inside RTL runs, mirror brackets; keep LTR/numbers forward.
    out: list[str] = []
    for tok in reversed(tokens):
        if _FA_CHAR_RE.search(tok):
            out.append(tok[::-1])
        elif tok in "()[]{}«»<>":
            out.append(tok.translate(_BRACKET_MIRROR))
        else:
            out.append(tok)
    return "".join(out).strip()


def fix_visually_reversed_text(text: str) -> str:
    """Apply line-by-line RTL reversal repair."""
    return "\n".join(fix_visually_reversed_line(line) for line in text.splitlines())


# Unambiguous Persian function words used to detect broken PDF ToUnicode CMaps.
_ENCODING_CHECK_FA_WORDS = frozenset(
    {
        "در", "به", "از", "که", "این", "است", "را", "با", "های", "برای", "شود",
        "کرد", "یک", "آن", "نیز", "دارد", "کنید", "باید", "باشد", "هست", "تا",
        "روی", "شد", "بود", "مورد", "می", "توسط", "همه", "اگر", "چون",
    }
)
_ENCODING_CHECK_FA_WORDS_REV = frozenset(w[::-1] for w in _ENCODING_CHECK_FA_WORDS)


def is_garbled_persian_text(text: str, *, min_words: int = 60, min_ratio: float = 0.04) -> bool:
    """
    Detect PDFs with substantial Persian script whose font ToUnicode CMap is corrupted.

    Healthy logical or visually-reversed Persian documents typically score 0.09–0.27;
    garbled font-remapped PDFs (e.g., broken ONLYOFFICE subsetted fonts) fall below 0.04.
    """
    if not text:
        return False
    words = [_normalize_yeh_kaf(w) for w in _WORD_RE.findall(text)]
    if len(words) < min_words:
        return False
    fwd = sum(1 for w in words if w in _ENCODING_CHECK_FA_WORDS)
    rev = sum(1 for w in words if w in _ENCODING_CHECK_FA_WORDS_REV)
    return ((fwd + rev) / len(words)) < min_ratio

