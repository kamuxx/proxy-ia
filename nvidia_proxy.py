"""Compatibility entry point for the original NVIDIA-only proxy.

The implementation now lives in ``ai_router``. Existing imports keep working
while new providers can be added without expanding this file.
"""

import asyncio
import logging
import random
import signal
import sys

from ai_router import http as _http
from ai_router import reasoning as _reasoning
from ai_router.app import app, create_app
from ai_router.config import load_settings
from ai_router.http import (
    CONNECT_TIMEOUT,
    MAX_RETRIES,
    MIN_REQUEST_INTERVAL,
    RATE_LIMITER,
    READ_TIMEOUT,
    RETRY_AFTER_CAP,
    RETRY_DELAYS,
    RETRY_JITTER_RATIO,
    RETRY_STATUSES,
    WINDOW_LIMIT,
    WINDOW_SECONDS,
    RateLimiter,
    error_response,
)
from ai_router.reasoning import (
    MAX_CACHE_ENTRIES,
    REASONING_CACHE,
    ReasoningCache,
    cache_from_completion,
    extract_message_reasoning,
    normalize_messages,
)
from uvicorn.logging import DefaultFormatter


def create_log_handler(stream=None, use_colors: bool | None = None):
    """Use Uvicorn's level colors without adding another logging dependency."""
    stream = sys.stdout if stream is None else stream
    if use_colors is None:
        use_colors = stream.isatty()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(
        DefaultFormatter(
            fmt="%(asctime)s [%(levelprefix)s] %(message)s",
            use_colors=use_colors,
        )
    )
    return handler


logging.basicConfig(
    level=logging.INFO,
    handlers=[create_log_handler()],
    force=True,
)


def sanitize_payload(payload: dict) -> dict:
    """Legacy contract: this helper mutates the supplied dictionary in place."""
    sanitized = _reasoning.sanitize_payload(payload)
    payload.clear()
    payload.update(sanitized)
    return payload


class StreamCapture(_reasoning.StreamCapture):
    """Legacy line API on top of the byte-safe streaming observer."""

    def feed_line(self, line: str) -> None:
        if line.startswith("data:"):
            data = line[5:].strip()
            if data and data != "[DONE]":
                self._process_event(line)

    def commit(self) -> None:
        self.save()


class RateLimiter(_http.RateLimiter):
    def __init__(
        self,
        min_interval: float = MIN_REQUEST_INTERVAL,
        max_rpm: int = WINDOW_LIMIT,
        window: float = WINDOW_SECONDS,
    ):
        super().__init__(min_interval, max_rpm, window)


def retry_delay(attempt: int, retry_after=None) -> float:
    """Keep legacy jitter and support both response objects and header strings."""
    header = retry_after.headers.get("retry-after") if hasattr(retry_after, "headers") else retry_after
    if header:
        try:
            value = float(header)
            if value >= 0:
                return min(value, float(RETRY_AFTER_CAP)) + random.uniform(0.3, 1.0)
        except (ValueError, TypeError):
            pass
    index = min(attempt, len(RETRY_DELAYS) - 1)
    base = RETRY_DELAYS[index]
    return base + random.uniform(0.5, 2.0)


async def send_upstream(payload: dict, client=None):
    """Legacy call signature; new code should use ai_router.http.send_upstream."""
    from ai_router.providers.nvidia import NvidiaAdapter

    settings = load_settings()
    adapter = NvidiaAdapter(settings.nvidia, reasoning_cache=REASONING_CACHE)
    return await _http.send_upstream(
        adapter, payload, client=client, rate_limiter=RATE_LIMITER
    )


def loop_factory():
    """Devuelve el event loop que debe usar el lanzador.

    Python 3.14 eliminó las clases ``*EventLoopPolicy`` (por ejemplo
    ``asyncio.SelectorEventLoopPolicy``), así que ya no se puede construir el
    loop con ``policy.new_event_loop()``. Ahora se entrega la clase del loop
    directamente a ``asyncio.run(..., loop_factory=...)``.

    En Windows se mantiene el loop "selector" (el que usaba el proxy antes).
    En el resto de plataformas se devuelve ``None`` para que asyncio elija su
    loop por defecto.
    """
    if sys.platform == "win32":
        return asyncio.SelectorEventLoop
    return None


async def main() -> None:
    import uvicorn

    settings = load_settings()
    config = uvicorn.Config(
        "ai_router.app:app",
        host=settings.host,
        port=settings.port,
        log_level="info",
        access_log=False,
        timeout_keep_alive=600,
        timeout_graceful_shutdown=5,
    )
    server = uvicorn.Server(config)
    loop = asyncio.get_running_loop()

    def _shutdown():
        server.should_exit = True

    if sys.platform == "win32":
        signal.signal(signal.SIGINT, lambda s, f: _shutdown())
        signal.signal(signal.SIGTERM, lambda s, f: _shutdown())
    else:
        for sig in (signal.SIGINT, signal.SIGTERM):
            loop.add_signal_handler(sig, _shutdown)

    logging.info("Local AI router starting on %s:%s", settings.host, settings.port)
    await server.serve()


if __name__ == "__main__":
    try:
        factory = loop_factory()
        if factory is None:
            asyncio.run(main())
        else:
            asyncio.run(main(), loop_factory=factory)
    except KeyboardInterrupt:
        print("\nProxy stopped.")
    except OSError as exc:
        if getattr(exc, "winerror", None) == 10048:
            settings = load_settings()
            print(f"\nPort {settings.port} is already in use. Stop the other instance first.")
            sys.exit(1)
        raise
