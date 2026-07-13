"""Backend entry point: builds the platform from the environment, starts
the orchestrator and serves the API/dashboard. Equivalent to
``aegis paper`` (or whatever AEGIS_MODE selects, LIVE excepted — LIVE
must go through ``aegis live`` so its interactive confirmation runs)."""

from __future__ import annotations

import asyncio
import sys

import uvicorn

from .api.app import create_app
from .core.config import Settings
from .core.errors import AegisError
from .core.logging import get_logger, setup_logging
from .core.modes import Mode
from .platform_assembly import build_platform

log = get_logger(__name__)


async def serve() -> None:
    settings = Settings()
    if settings.mode == Mode.LIVE:
        raise AegisError("LIVE mode must be started via `aegis live` (interactive interlock)")
    platform = build_platform(settings)
    app = create_app(platform)
    await platform.orchestrator.start()
    log.info("AEGIS running mode=%s profile=%s dashboard=http://%s:%d/",
             settings.mode.value, settings.profile.value, settings.api_host, settings.api_port)
    server = uvicorn.Server(uvicorn.Config(app, host=settings.api_host,
                                           port=settings.api_port, log_level="warning"))
    try:
        await server.serve()
    finally:
        await platform.orchestrator.stop()


def main() -> int:
    setup_logging()
    try:
        asyncio.run(serve())
    except AegisError as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
