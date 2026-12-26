"""Curated local embedding model presets (PyTorch and lightweight ONNX INT8)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class ModelPreset:
    preset_id: str
    label: str
    repo_id: str
    backend: str          # 'onnx' | 'sentence-transformers'
    dimension: int
    pooling: str          # 'cls' | 'mean'
    approx_size_mb: int
    languages: str
    notes: str
    query_prefix: str = ""
    passage_prefix: str = ""
    max_length: int = 512
    allow_patterns: tuple[str, ...] = ()

    @property
    def profile_id(self) -> str:
        short = self.preset_id.lower()
        return f"{short}:{self.dimension}:v1"

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["profile_id"] = self.profile_id
        data["allow_patterns"] = list(self.allow_patterns)
        return data


DEFAULT_PRESET_ID = "bge-m3-onnx-int8"

_ONNX_COMMON_FILES = (
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
)

MODEL_PRESETS: tuple[ModelPreset, ...] = (
    ModelPreset(
        preset_id="bge-m3-onnx-int8",
        label="BGE-M3 (ONNX INT8)",
        repo_id="Xenova/bge-m3",
        backend="onnx",
        dimension=1024,
        pooling="cls",
        approx_size_mb=570,
        languages="100+ (strong Persian)",
        notes="Recommended: quantized BGE-M3 on CPU with zero PyTorch install.",
        max_length=512,
        allow_patterns=(*_ONNX_COMMON_FILES, "onnx/model_quantized.onnx"),
    ),
    ModelPreset(
        preset_id="multilingual-e5-small-onnx-int8",
        label="Multilingual E5-Small (ONNX INT8)",
        repo_id="Xenova/multilingual-e5-small",
        backend="onnx",
        dimension=384,
        pooling="mean",
        approx_size_mb=120,
        languages="100+ (good Persian)",
        notes="Ultra-lightweight multilingual CPU option (~120 MB).",
        query_prefix="query: ",
        passage_prefix="passage: ",
        max_length=512,
        allow_patterns=(*_ONNX_COMMON_FILES, "onnx/model_quantized.onnx"),
    ),
    ModelPreset(
        preset_id="bge-m3",
        label="BGE-M3 (Full PyTorch)",
        repo_id="BAAI/bge-m3",
        backend="sentence-transformers",
        dimension=1024,
        pooling="cls",
        approx_size_mb=2200,
        languages="100+ (strong Persian)",
        notes="Highest quality & 8192-token context. Requires [ai] PyTorch extras.",
        max_length=8192,
    ),
    ModelPreset(
        preset_id="multilingual-e5-small",
        label="Multilingual E5-Small (PyTorch)",
        repo_id="intfloat/multilingual-e5-small",
        backend="sentence-transformers",
        dimension=384,
        pooling="mean",
        approx_size_mb=470,
        languages="100+ (good Persian)",
        notes="Light PyTorch multilingual model. Requires [ai] extras.",
        query_prefix="query: ",
        passage_prefix="passage: ",
        max_length=512,
    ),
    ModelPreset(
        preset_id="paraphrase-multilingual-minilm",
        label="Multilingual MiniLM-L12 (PyTorch)",
        repo_id="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        backend="sentence-transformers",
        dimension=384,
        pooling="mean",
        approx_size_mb=470,
        languages="50+ (good Persian)",
        notes="Fast multilingual PyTorch model, no query/passage prefixes needed.",
        max_length=256,
    ),
    ModelPreset(
        preset_id="bge-small-en-v1.5",
        label="BGE-Small EN v1.5 (PyTorch)",
        repo_id="BAAI/bge-small-en-v1.5",
        backend="sentence-transformers",
        dimension=384,
        pooling="cls",
        approx_size_mb=130,
        languages="English only",
        notes="Fastest small English-only model (not ideal for Persian docs).",
        max_length=512,
    ),
)

_PRESETS_BY_ID: dict[str, ModelPreset] = {p.preset_id: p for p in MODEL_PRESETS}


def list_presets() -> list[dict[str, Any]]:
    return [p.to_dict() for p in MODEL_PRESETS]


def get_preset(preset_id: str | None) -> ModelPreset:
    if preset_id and preset_id in _PRESETS_BY_ID:
        return _PRESETS_BY_ID[preset_id]
    return _PRESETS_BY_ID[DEFAULT_PRESET_ID]


def has_preset(preset_id: str) -> bool:
    return preset_id in _PRESETS_BY_ID
