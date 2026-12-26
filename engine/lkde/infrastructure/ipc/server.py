"""Thread-safe newline-delimited JSON-RPC 2.0 stdio server."""

from __future__ import annotations

import logging
import threading
from typing import Any, Callable, TextIO

from lkde.domain.errors import EngineError, ErrorCode
from lkde.infrastructure.ipc.protocol import (
    RequestId,
    format_error,
    format_notification,
    format_result,
    parse_request_line,
)

logger = logging.getLogger("lkde.ipc")

MethodHandler = Callable[[dict[str, Any]], Any]


class JsonRpcServer:
    """Reads JSON-RPC requests line-by-line and serializes writes under a lock."""

    def __init__(self, in_stream: TextIO, out_stream: TextIO) -> None:
        self._in = in_stream
        self._out = out_stream
        self._write_lock = threading.Lock()
        self._handlers: dict[str, MethodHandler] = {}
        self._stop_event = threading.Event()

    def register(self, method: str, handler: MethodHandler) -> None:
        self._handlers[method] = handler

    def notify(self, method: str, params: dict[str, Any]) -> None:
        """Emit a JSON-RPC notification safely from any thread."""
        self._write_line(format_notification(method, params))

    def request_stop(self) -> None:
        """Signal the server loop to exit after sending the current response."""
        self._stop_event.set()

    def _write_line(self, line: str) -> None:
        with self._write_lock:
            self._out.write(line + "\n")
            self._out.flush()

    def _handle_line(self, raw_line: str) -> None:
        req_id: RequestId = None
        is_notification = False
        try:
            req = parse_request_line(raw_line)
            req_id = req.id
            is_notification = req.is_notification

            handler = self._handlers.get(req.method)
            if handler is None:
                raise EngineError(
                    ErrorCode.METHOD_NOT_FOUND,
                    f"Method not found: {req.method}",
                    {"method": req.method},
                )

            result = handler(req.params)
            if not is_notification:
                self._write_line(format_result(req_id, result))
        except EngineError as exc:
            logger.warning(
                "RPC request error",
                extra={"code": exc.code, "error_msg": exc.message},
            )
            if not is_notification:
                self._write_line(format_error(req_id, exc))
        except Exception as exc:
            logger.exception("Unhandled exception while handling RPC request")
            if not is_notification:
                self._write_line(
                    format_error(
                        req_id,
                        EngineError(ErrorCode.INTERNAL_ERROR, f"Internal engine error: {exc}"),
                    )
                )

    def serve_forever(self) -> int:
        """Process incoming lines until EOF or request_stop()."""
        logger.info("JSON-RPC stdio server started", extra={"handlers": sorted(self._handlers)})
        while not self._stop_event.is_set():
            line = self._in.readline()
            if not line:
                logger.info("IPC stdin closed (EOF); shutting down")
                break
            stripped = line.strip()
            if not stripped:
                continue
            self._handle_line(stripped)
        logger.info("JSON-RPC stdio server stopped")
        return 0
