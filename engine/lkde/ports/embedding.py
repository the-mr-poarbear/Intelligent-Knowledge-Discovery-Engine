"""Embedding provider port (keeps embedding models swappable for evaluation)."""

from __future__ import annotations

from typing import Protocol


class EmbeddingProvider(Protocol):
    """Generates normalized dense vector embeddings locally."""

    @property
    def profile_id(self) -> str:
        """Stable identifier combining model and dim, e.g. 'bge-m3:1024:v1'."""
        ...

    @property
    def model_id(self) -> str: ...

    @property
    def dimension(self) -> int: ...

    @property
    def is_loaded(self) -> bool: ...

    @property
    def device(self) -> str: ...

    def is_available(self) -> bool:
        """Return True if local model weights are present and ready offline."""
        ...

    def embed_documents(self, texts: list[str], *, batch_size: int = 16) -> list[list[float]]:
        """Embed a batch of document chunks into L2-normalized dense vectors."""
        ...

    def embed_query(self, query: str) -> list[float]:
        """Embed a single natural-language search query."""
        ...

    def unload(self) -> None:
        """Release model weights from RAM/VRAM."""
        ...
