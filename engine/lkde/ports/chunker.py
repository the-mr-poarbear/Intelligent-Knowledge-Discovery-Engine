"""Chunker protocol so chunking strategies stay replaceable and eval-comparable."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from typing import Protocol

from lkde.domain.models import ChunkDraft, ParsedSegment


class Chunker(Protocol):
    """Splits a stream of ParsedSegments into ChunkDraft records."""

    @property
    def name(self) -> str: ...

    def chunk(
        self,
        segments: Iterable[ParsedSegment],
        *,
        chunk_size: int,
        chunk_overlap: int,
    ) -> Iterator[ChunkDraft]: ...
