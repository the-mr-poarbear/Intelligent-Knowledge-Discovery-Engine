"""JSON-RPC 2.0 message parsing, validation, and encoding."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from lkde.domain.errors import EngineError, ErrorCode

JSONRPC_VERSION = "2.0"
RequestId = int | str | None


@dataclass(frozen=True, slots=True)
class RpcRequest:
    method: str
    params: dict[str, Any]
    id: RequestId
    is_notification: bool


def parse_request_line(raw_line: str) -> RpcRequest:
    """Parse and validate a single newline-delimited JSON-RPC 2.0 message."""
    try:
        payload = json.loads(raw_line)
    except json.JSONDecodeError as exc:
        raise EngineError(
            ErrorCode.PARSE_ERROR,
            f"Invalid JSON: {exc.msg}",
        ) from exc

    if not isinstance(payload, dict):
        raise EngineError(ErrorCode.INVALID_REQUEST, "JSON-RPC payload must be an object.")

    if payload.get("jsonrpc") != JSONRPC_VERSION:
        raise EngineError(ErrorCode.INVALID_REQUEST, "Expected jsonrpc version '2.0'.")

    method = payload.get("method")
    if not isinstance(method, str) or not method.strip():
        raise EngineError(ErrorCode.INVALID_REQUEST, "Field 'method' must be a non-empty string.")

    has_id = "id" in payload
    req_id = payload.get("id")
    if has_id and not isinstance(req_id, (int, str, type(None))):
        raise EngineError(ErrorCode.INVALID_REQUEST, "Field 'id' must be a string, number, or null.")
    if isinstance(req_id, bool):
        raise EngineError(ErrorCode.INVALID_REQUEST, "Field 'id' must not be a boolean.")

    params = payload.get("params")
    if params is None:
        normalized_params: dict[str, Any] = {}
    elif isinstance(params, dict):
        normalized_params = params
    else:
        raise EngineError(
            ErrorCode.INVALID_PARAMS,
            "Field 'params' must be an object when provided.",
        )

    return RpcRequest(
        method=method,
        params=normalized_params,
        id=req_id if has_id else None,
        is_notification=not has_id,
    )


def format_result(req_id: RequestId, result: Any) -> str:
    """Encode a JSON-RPC 2.0 success response as a single line."""
    return json.dumps(
        {"jsonrpc": JSONRPC_VERSION, "id": req_id, "result": result},
        ensure_ascii=False,
        separators=(",", ":"),
    )


def format_error(req_id: RequestId, error: EngineError) -> str:
    """Encode a JSON-RPC 2.0 error response as a single line."""
    return json.dumps(
        {"jsonrpc": JSONRPC_VERSION, "id": req_id, "error": error.to_rpc_dict()},
        ensure_ascii=False,
        separators=(",", ":"),
    )


def format_notification(method: str, params: dict[str, Any]) -> str:
    """Encode a JSON-RPC 2.0 server->client notification as a single line."""
    return json.dumps(
        {"jsonrpc": JSONRPC_VERSION, "method": method, "params": params},
        ensure_ascii=False,
        separators=(",", ":"),
    )
