"""Unit tests for Phase 1 EngineService lifecycle and handlers."""

from __future__ import annotations

from pathlib import Path

import pytest

from lkde import PROTOCOL_VERSION
from lkde.application.engine import EngineService
from lkde.domain.errors import EngineError, ErrorCode


def test_requires_initialize_before_overview(tmp_path: Path) -> None:
    service = EngineService()
    with pytest.raises(EngineError) as exc_info:
        service.get_overview({})
    assert exc_info.value.code == ErrorCode.ENGINE_NOT_INITIALIZED

    # Ping works even before initialize
    ping = service.ping({})
    assert ping["ok"] is True
    assert ping["initialized"] is False


def test_initialize_creates_dirs_and_emits_status(tmp_path: Path) -> None:
    events: list[tuple[str, dict]] = []
    shutdown_called = False

    def on_shutdown() -> None:
        nonlocal shutdown_called
        shutdown_called = True

    service = EngineService(
        notifier=lambda m, p: events.append((m, p)),
        on_shutdown=on_shutdown,
    )

    init_res = service.initialize(
        {"protocol_version": PROTOCOL_VERSION, "data_dir": str(tmp_path), "log_level": "DEBUG"}
    )
    assert init_res["protocol_version"] == PROTOCOL_VERSION
    assert init_res["phase"] == 6
    assert init_res["capabilities"]["indexing"] is True
    assert init_res["capabilities"]["embeddings"] is True
    assert init_res["capabilities"]["search"] is True
    assert init_res["capabilities"]["watcher"] is True
    assert init_res["capabilities"]["evaluation"] is True
    assert (tmp_path / "db" / "lkde.sqlite").is_file()
    assert (tmp_path / "db").is_dir()
    assert (tmp_path / "qdrant").is_dir()
    assert (tmp_path / "models").is_dir()
    assert (tmp_path / "logs").is_dir()
    assert events[0][0] == "system.status"
    assert events[0][1]["state"] == "ready"

    # Write dummy cached ONNX model files (tokenizer.json + onnx/model_quantized.onnx) and verify detection
    model_dir = tmp_path / "models" / "bge-m3-onnx-int8"
    (model_dir / "onnx").mkdir(parents=True)
    (model_dir / "tokenizer.json").write_text("{}", encoding="utf-8")
    (model_dir / "onnx" / "model_quantized.onnx").write_bytes(b"weights")

    overview = service.get_overview({})
    assert overview["engine_state"] == "ready"
    assert overview["stats"]["indexed_documents"] == 0
    assert overview["model"]["preset_id"] == "bge-m3-onnx-int8"
    assert overview["model"]["library"] == "onnxruntime"
    assert overview["model"]["is_cached"] is True
    assert overview["model"]["size_bytes"] == 9
    assert overview["storage"]["models_bytes"] == 9

    # Switching preset persists in SQLite and updates active model metadata
    switched = service.settings_set_model_preset({"preset_id": "multilingual-e5-small-onnx-int8"})
    assert switched["model"]["preset_id"] == "multilingual-e5-small-onnx-int8"
    assert switched["model"]["dimension"] == 384
    assert switched["model"]["is_cached"] is False
    assert len(service.settings_list_model_presets({})["presets"]) >= 4

    assert service.shutdown({}) == {"ok": True}
    assert shutdown_called is True


def test_initialize_rejects_mismatched_protocol() -> None:
    service = EngineService()
    with pytest.raises(EngineError) as exc_info:
        service.initialize({"protocol_version": "9.9"})
    assert exc_info.value.code == ErrorCode.VALIDATION_ERROR
