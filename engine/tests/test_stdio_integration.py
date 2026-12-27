"""Integration test: spawns the real Python sidecar over stdio pipes."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

ENGINE_ROOT = Path(__file__).resolve().parent.parent


def _send(proc: subprocess.Popen[str], payload: dict) -> None:
    assert proc.stdin is not None
    proc.stdin.write(json.dumps(payload) + "\n")
    proc.stdin.flush()


def _recv(proc: subprocess.Popen[str]) -> dict:
    assert proc.stdout is not None
    line = proc.stdout.readline()
    assert line, f"Unexpected EOF from sidecar. stderr={proc.stderr.read() if proc.stderr else ''}"
    return json.loads(line)


def test_sidecar_stdio_roundtrip(tmp_path: Path) -> None:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ENGINE_ROOT)
    env["LOCALAPPDATA"] = str(tmp_path)

    proc = subprocess.Popen(
        [sys.executable, "-m", "lkde"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        cwd=str(ENGINE_ROOT),
        env=env,
    )
    try:
        # 1. Calling overview before init returns ENGINE_NOT_INITIALIZED
        _send(proc, {"jsonrpc": "2.0", "id": 1, "method": "system.get_overview"})
        resp = _recv(proc)
        assert resp["id"] == 1
        assert resp["error"]["code"] == -32001

        # 2. Invalid JSON returns PARSE_ERROR without killing server
        assert proc.stdin is not None
        proc.stdin.write("{not valid json\n")
        proc.stdin.flush()
        resp = _recv(proc)
        assert resp["error"]["code"] == -32700

        # 3. Initialize emits system.status notification then result
        _send(
            proc,
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "system.initialize",
                "params": {"protocol_version": "1.0", "data_dir": str(tmp_path / "runtime")},
            },
        )
        note = _recv(proc)
        assert "id" not in note
        assert note["method"] == "system.status"
        assert note["params"]["state"] == "ready"

        init_resp = _recv(proc)
        assert init_resp["id"] == 2
        assert init_resp["result"]["protocol_version"] == "1.0"
        engine_pid = init_resp["result"]["pid"]
        assert isinstance(engine_pid, int) and engine_pid > 0

        # 4. Ping returns live PID & memory (matches initialize; venv redirector on Windows wraps real python.exe)
        _send(proc, {"jsonrpc": "2.0", "id": 3, "method": "system.ping"})
        ping_resp = _recv(proc)
        assert ping_resp["id"] == 3
        assert ping_resp["result"]["ok"] is True
        assert ping_resp["result"]["pid"] == engine_pid
        assert ping_resp["result"]["memory_mb"] >= 0

        # 5. Unknown method returns METHOD_NOT_FOUND
        _send(proc, {"jsonrpc": "2.0", "id": 4, "method": "does.not_exist"})
        unk_resp = _recv(proc)
        assert unk_resp["id"] == 4
        assert unk_resp["error"]["code"] == -32601

        # 5b. Live search.query works over stdio IPC
        _send(proc, {"jsonrpc": "2.0", "id": 40, "method": "search.query", "params": {"query": "hello", "mode": "keyword"}})
        sr_resp = _recv(proc)
        assert sr_resp["id"] == 40
        assert sr_resp["result"]["mode"] == "keyword"
        assert sr_resp["result"]["results"] == []

        # 6. Graceful shutdown exits with code 0
        _send(proc, {"jsonrpc": "2.0", "id": 5, "method": "system.shutdown"})
        stop_note = _recv(proc)
        assert stop_note["method"] == "system.status"
        assert stop_note["params"]["state"] == "stopping"

        stop_resp = _recv(proc)
        assert stop_resp["id"] == 5
        assert stop_resp["result"]["ok"] is True

        assert proc.wait(timeout=5) == 0
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=3)


def test_stdout_isolation_prevents_ipc_corruption() -> None:
    """print() and direct os.write(1, ...) must be redirected away from IPC fd."""
    script = (
        "import json, os, sys; "
        "from lkde.infrastructure.logging import isolate_ipc_stdout; "
        "ipc_out = isolate_ipc_stdout(); "
        "print('stray python print'); "
        "os.write(1, b'stray c-level write\\n'); "
        "ipc_out.write(json.dumps({'ok': True}) + '\\n'); "
        "ipc_out.flush(); "
        "ipc_out.close()"
    )
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ENGINE_ROOT)
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env,
        timeout=5,
        check=True,
    )
    assert result.stdout.strip() == '{"ok": true}'
    assert "stray python print" in result.stderr
    assert "stray c-level write" in result.stderr

