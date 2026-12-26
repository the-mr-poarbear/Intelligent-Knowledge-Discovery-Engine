"""Structure-aware recursive chunker preserving source locations and overlaps."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable, Iterator

from lkde.domain.models import ChunkDraft, ParsedSegment, SourceLocation
from lkde.infrastructure.text.normalize import estimate_token_count, normalize_for_index

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?؟])\s+")


class RecursiveStructureChunker:
    """
    Splits each ParsedSegment along paragraph -> line -> sentence -> word boundaries.

    Never mixes content across distinct PDF pages or Markdown heading sections so
    citations remain accurate.
    """

    @property
    def name(self) -> str:
        return "recursive_structure_v1"

    def chunk(
        self,
        segments: Iterable[ParsedSegment],
        *,
        chunk_size: int = 1000,
        chunk_overlap: int = 180,
    ) -> Iterator[ChunkDraft]:
        target = max(100, int(chunk_size))
        overlap = max(0, min(int(chunk_overlap), target // 2))
        chunk_index = 0

        for segment in segments:
            text = segment.text.strip()
            if not text:
                continue

            pieces = _split_recursive(text, target)
            merged = _merge_with_overlap(pieces, target, overlap)

            cursor = 0
            for piece_text in merged:
                clean_piece = piece_text.strip()
                if not clean_piece:
                    continue
                pos = text.find(clean_piece[: min(40, len(clean_piece))], cursor)
                if pos == -1:
                    pos = max(0, cursor)
                char_start = pos
                char_end = pos + len(clean_piece)
                cursor = max(cursor, char_start + max(1, len(clean_piece) - overlap))

                base_loc = segment.location
                location = SourceLocation(
                    type=base_loc.type,
                    page=base_loc.page,
                    heading_path=base_loc.heading_path,
                    line_start=base_loc.line_start,
                    line_end=base_loc.line_end,
                    para_start=base_loc.para_start,
                    para_end=base_loc.para_end,
                    char_start=char_start,
                    char_end=char_end,
                )
                norm = normalize_for_index(clean_piece)
                text_hash = hashlib.sha256(clean_piece.encode("utf-8")).hexdigest()
                yield ChunkDraft(
                    chunk_index=chunk_index,
                    text=clean_piece,
                    normalized_text=norm,
                    text_hash=text_hash,
                    token_count=estimate_token_count(clean_piece),
                    char_count=len(clean_piece),
                    location=location,
                    metadata={**segment.metadata, "chunker": self.name},
                )
                chunk_index += 1


def _split_recursive(text: str, target: int) -> list[str]:
    if len(text) <= target:
        return [text]

    # Try paragraphs first, then lines, then sentences, then hard word wrap.
    for splitter in (
        lambda t: [p for p in t.split("\n\n") if p.strip()],
        lambda t: [ln for ln in t.split("\n") if ln.strip()],
        lambda t: [s for s in _SENTENCE_SPLIT_RE.split(t) if s.strip()],
    ):
        parts = splitter(text)
        if len(parts) > 1:
            result: list[str] = []
            for part in parts:
                if len(part) <= target:
                    result.append(part.strip())
                else:
                    result.extend(_split_recursive(part.strip(), target))
            return result

    return _split_by_words(text, target)


def _split_by_words(text: str, target: int) -> list[str]:
    words = text.split()
    if not words:
        return []
    out: list[str] = []
    cur: list[str] = []
    cur_len = 0
    for word in words:
        if len(word) > target:
            if cur:
                out.append(" ".join(cur))
                cur = []
                cur_len = 0
            for i in range(0, len(word), target):
                out.append(word[i : i + target])
            continue
        add_len = len(word) + (1 if cur else 0)
        if cur and cur_len + add_len > target:
            out.append(" ".join(cur))
            cur = [word]
            cur_len = len(word)
        else:
            cur.append(word)
            cur_len += add_len
    if cur:
        out.append(" ".join(cur))
    return out


def _merge_with_overlap(pieces: list[str], target: int, overlap: int) -> list[str]:
    if not pieces:
        return []
    merged: list[str] = []
    current = ""
    for piece in pieces:
        if not current:
            current = piece
            continue
        candidate = f"{current}\n\n{piece}"
        if len(candidate) <= target:
            current = candidate
            continue
        merged.append(current)
        if overlap > 0:
            tail = current[-overlap:]
            # Snap overlap start forward to a word boundary to avoid broken words.
            space_idx = tail.find(" ")
            if space_idx != -1 and space_idx < len(tail) - 1:
                tail = tail[space_idx + 1 :]
            combined = f"{tail}\n\n{piece}".strip()
            current = combined
        else:
            current = piece
    if current:
        merged.append(current)
    return merged
