"""Unit tests for JSON-RPC 2.0 protocol parsing and encoding."""

from __future__ import annotations

import json

import pytest

from lkde.domain.errors import EngineError, ErrorCode
from lkde.infrastructure.ipc.protocol import (
    format_error,
    format_notification,
    format_result,
    parse_request_line,
)


def test_parse_valid_request() -> None:
    req = parse_request_line('{"jsonrpc":"2.0","id":7,"method":"system.ping","params":{}}')
    assert req.id == 7
    assert req.method == "system.ping"
    assert req.params == {}
    assert req.is_notification is False


def test_parse_notification_without_id() -> None:
    req = parse_request_line('{"jsonrpc":"2.0","method":"client.ready"}')
    assert req.id is None
    assert req.is_notification is True
    assert req.params == {}


@pytest.mark.parametrize(
    "raw,expected_code",
    [
        ("{bad json", ErrorCode.PARSE_ERROR),
        ("[]", ErrorCode.INVALID_REQUEST),
        ('{"jsonrpc":"1.0","id":1,"method":"x"}', ErrorCode.INVALID_REQUEST),
        ('{"jsonrpc":"2.0","id":1,"method":""}', ErrorCode.INVALID_REQUEST),
        ('{"jsonrpc":"2.0","id":true,"method":"x"}', ErrorCode.INVALID_REQUEST),
        ('{"jsonrpc":"2.0","id":1,"method":"x","params":[1,2]}', ErrorCode.INVALID_PARAMS),
    ],
)
def test_parse_invalid_messages(raw: str, expected_code: int) -> None:
    with pytest.raises(EngineError) as exc_info:
        parse_request_line(raw)
    assert exc_info.value.code == expected_code


def test_format_helpers_emit_valid_single_line_json() -> None:
    res = json.loads(format_result(1, {"ok": True}))
    assert res == {"jsonrpc": "2.0", "id": 1, "result": {"ok": True}}

    err = json.loads(format_error(2, EngineError(ErrorCode.METHOD_NOT_FOUND, "Missing")))
    assert err == {"jsonrpc": "2.0", "id": 2, "error": {"code": -32601, "message": "Missing"}}

    note = json.loads(format_notification("system.status", {"state": "ready"}))
    assert note == {"jsonrpc": "2.0", "method": "system.status", "params": {"state": "ready"}}
    assert "id" not in note
