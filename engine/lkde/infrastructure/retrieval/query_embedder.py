"""Query embedding module decoupled from vector search."""

from __future__ import annotations

import time
from typing import Any


class QueryEmbedder:
    def __init__(self, provider: Any) -> None:
        self._provider = provider

    def set_provider(self, provider: Any) -> None:
        self._provider = provider

    def is_available(self) -> bool:
        return self._provider is not None and bool(self._provider.is_available())

    @property
    def profile_id(self) -> str:
        return str(self._provider.profile_id)

    def embed(self, query: str) -> tuple[list[float], float]:
        """Return (vector, latency_ms)."""
        start = time.perf_counter()
        vector = self._provider.embed_query(query)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        return vector, round(elapsed_ms, 2)
