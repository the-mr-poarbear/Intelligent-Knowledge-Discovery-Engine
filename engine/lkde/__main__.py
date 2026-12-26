"""Entrypoint for the Local Knowledge Discovery Engine Python sidecar."""

from __future__ import annotations

import logging
import sys

from lkde.application.engine import EngineService
from lkde.infrastructure.ipc.server import JsonRpcServer
from lkde.infrastructure.logging import configure_logging, isolate_ipc_stdout
from lkde.infrastructure.paths import resolve_engine_paths


def main() -> int:
    # Claim raw stdout fd for JSON-RPC before any library can write to it.
    ipc_out = isolate_ipc_stdout()

    # Bootstrap logging to default local log path; system.initialize can re-target it.
    default_paths = resolve_engine_paths()
    configure_logging(default_paths.log_path, level="INFO")
    logger = logging.getLogger("lkde.main")
    logger.info("Starting LKDE Python engine sidecar")

    # Ensure UTF-8 decoding on stdin regardless of Windows console code page.
    if hasattr(sys.stdin, "reconfigure"):
        sys.stdin.reconfigure(encoding="utf-8", errors="replace")

    server = JsonRpcServer(in_stream=sys.stdin, out_stream=ipc_out)
    service = EngineService(
        notifier=server.notify,
        on_shutdown=server.request_stop,
    )
    service.register_handlers(server)

    try:
        return server.serve_forever()
    finally:
        try:
            ipc_out.close()
        except OSError:
            pass


if __name__ == "__main__":
    raise SystemExit(main())
