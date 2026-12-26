"""Factory constructing the right EmbeddingProvider for a selected ModelPreset."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from lkde.infrastructure.embeddings.bge_m3 import SentenceTransformersEmbeddingProvider
from lkde.infrastructure.embeddings.catalog import ModelPreset
from lkde.infrastructure.embeddings.onnx_provider import OnnxEmbeddingProvider


def build_embedding_provider(
    *,
    preset: ModelPreset,
    models_root: Path,
    local_dir_override: Path | None = None,
) -> Any:
    if preset.backend == "onnx":
        return OnnxEmbeddingProvider(
            preset=preset,
            models_root=models_root,
            local_dir_override=local_dir_override,
        )
    return SentenceTransformersEmbeddingProvider(
        models_root=models_root,
        preset=preset,
        local_dir_override=local_dir_override,
    )
