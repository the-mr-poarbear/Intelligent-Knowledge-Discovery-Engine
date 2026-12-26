"""Structured domain & JSON-RPC error definitions."""

from __future__ import annotations

from typing import Any


class ErrorCode:
    PARSE_ERROR = -32700
    INVALID_REQUEST = -32600
    METHOD_NOT_FOUND = -32601
    INVALID_PARAMS = -32602
    INTERNAL_ERROR = -32603

    ENGINE_NOT_INITIALIZED = -32001
    JOB_CONFLICT = -32002
    JOB_NOT_FOUND = -32003
    MODEL_UNAVAILABLE = -32004
    STORAGE_ERROR = -32005
    VALIDATION_ERROR = -32006
    DOCUMENT_NOT_FOUND = -32007
    CANCELLED = -32008


class EngineError(Exception):
    """Base structured error mapped directly to a JSON-RPC error object."""

    def __init__(
        self,
        code: int,
        message: str,
        data: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.data = data

    def to_rpc_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"code": self.code, "message": self.message}
        if self.data is not None:
            payload["data"] = self.data
        return payload
