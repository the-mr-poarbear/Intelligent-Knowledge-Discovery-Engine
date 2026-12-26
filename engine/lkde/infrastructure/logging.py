"""Structured JSON rotating file logging & safe OS-level stdout isolation."""

from __future__ import annotations

import json
import logging
import os
import sys
from datetime import datetime, timezone
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import BinaryIO, TextIO

_RESERVED_RECORD_ATTRS = frozenset(logging.makeLogRecord({}).__dict__.keys())


class JsonFormatter(logging.Formatter):
    """Render log records as single-line structured JSON objects."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, object] = {
            "ts": datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        for key, value in record.__dict__.items():
            if key not in _RESERVED_RECORD_ATTRS and key != "message":
                payload[key] = value
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False, default=str)


def configure_logging(log_path: Path, level: str = "INFO") -> logging.Logger:
    """Configure rotating JSON log file + stderr fallback handler."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    root_logger = logging.getLogger("lkde")
    root_logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    root_logger.propagate = False

    # Avoid duplicating handlers if re-initialized.
    for existing in list(root_logger.handlers):
        existing.close()
        root_logger.removeHandler(existing)

    formatter = JsonFormatter()

    file_handler = RotatingFileHandler(
        log_path,
        maxBytes=5 * 1024 * 1024,
        backupCount=3,
        encoding="utf-8",
    )
    file_handler.setFormatter(formatter)
    root_logger.addHandler(file_handler)

    stderr_handler = logging.StreamHandler(sys.stderr)
    stderr_handler.setFormatter(formatter)
    root_logger.addHandler(stderr_handler)

    return root_logger


def isolate_ipc_stdout() -> TextIO:
    """
    Claim the original process stdout exclusively for JSON-RPC framing.

    Duplicates OS fd 1 for IPC writes and redirects OS fd 1 (and sys.stdout)
    to fd 2 (stderr), ensuring print() and C-extension output never corrupt IPC.
    """
    sys.stdout.flush()
    original_fd = os.dup(1)
    os.dup2(2, 1)
    # Keep Python's sys.stdout pointing at stderr so standard prints are harmless.
    sys.stdout = sys.stderr
    raw_stream: BinaryIO = os.fdopen(original_fd, mode="wb", buffering=0)
    return _LineFlushingTextWriter(raw_stream)


class _LineFlushingTextWriter:
    """Minimal UTF-8 text wrapper around an unbuffered binary IPC stream."""

    def __init__(self, binary_stream: BinaryIO) -> None:
        self._stream = binary_stream

    def write(self, data: str) -> int:
        encoded = data.encode("utf-8")
        self._stream.write(encoded)
        return len(data)

    def flush(self) -> None:
        self._stream.flush()

    def close(self) -> None:
        self._stream.close()
