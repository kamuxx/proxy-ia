"""Fase 8: cierre forzado del servidor sin ruido de ``CancelledError``.

Un Ctrl+C (o el vencimiento de ``timeout_graceful_shutdown``) cancela la tarea
que esta esperando al proveedor. Eso NO es un fallo del router: es el cliente
yendo se. El contrato que fijan estas pruebas:

1. Un ``send_upstream`` cancelado reporta ``cancelled`` y propaga la
   cancelacion: la tarea termina cancelada, no como error de aplicacion.
2. ``install_shutdown_cancellation_filter`` descarta el ruido de
   ``CancelledError`` en ``uvicorn.error`` y conserva los errores reales.
3. Un servidor uvicorn real apagado a la fuerza mientras hay un request en
   vuelo no imprime ni un solo traceback.
"""

from __future__ import annotations

import asyncio
import io
import logging
import unittest

import httpx
import uvicorn

from ai_router.app import create_app, install_shutdown_cancellation_filter
from ai_router.http import send_upstream
from ai_router.providers.deepseek import DeepSeekAdapter
from ai_router.types import AppSettings, ProviderConfig


def provider_config(name: str, **overrides) -> ProviderConfig:
    return ProviderConfig(
        name=name,
        api_key="test-key",
        url=f"https://{name}.test/chat/completions",
        model=f"{name}-model",
        max_retries=1,
        **overrides,
    )


def settings_for(*names: str) -> AppSettings:
    providers = {name: provider_config(name) for name in ("nvidia", "deepseek", "google")}
    return AppSettings(
        nvidia=providers["nvidia"],
        deepseek=providers["deepseek"],
        google=providers["google"],
        router_providers=names or ("nvidia",),
        router_max_total_attempts=len(names) or 1,
    )


def blocking_transport() -> httpx.MockTransport:
    """Upstream que nunca responde: deja el request vivo hasta que lo cancelen."""

    async def handler(request: httpx.Request) -> httpx.Response:
        await asyncio.Event().wait()
        raise AssertionError("unreachable")

    return httpx.MockTransport(handler)


class CancelledUpstreamTests(unittest.IsolatedAsyncioTestCase):
    async def test_cancelled_send_upstream_reports_cancelled(self) -> None:
        client = httpx.AsyncClient(transport=blocking_transport())
        self.addAsyncCleanup(client.aclose)
        outcomes: list[str] = []

        task = asyncio.create_task(
            send_upstream(
                DeepSeekAdapter(provider_config("deepseek")),
                {"model": "deepseek-model", "messages": [], "stream": True},
                client=client,
                on_complete=outcomes.append,
            )
        )
        await asyncio.sleep(0.05)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task

        self.assertEqual(outcomes, ["cancelled"])


class ShutdownFilterTests(unittest.IsolatedAsyncioTestCase):
    def test_filter_drops_cancelled_records(self) -> None:
        install_shutdown_cancellation_filter()
        logger = logging.getLogger("uvicorn.error")
        stream = io.StringIO()
        handler = logging.StreamHandler(stream)
        handler.setFormatter(logging.Formatter("%(levelname)s %(message)s"))
        logger.addHandler(handler)
        self.addCleanup(logger.removeHandler, handler)

        try:
            raise asyncio.CancelledError
        except asyncio.CancelledError:
            logger.error("Exception in ASGI application\n", exc_info=True)

        self.assertEqual(stream.getvalue(), "")

    def test_filter_keeps_real_errors(self) -> None:
        install_shutdown_cancellation_filter()
        logger = logging.getLogger("uvicorn.error")
        stream = io.StringIO()
        handler = logging.StreamHandler(stream)
        handler.setFormatter(logging.Formatter("%(levelname)s %(message)s"))
        logger.addHandler(handler)
        self.addCleanup(logger.removeHandler, handler)

        try:
            raise RuntimeError("boom")
        except RuntimeError:
            logger.error("Exception in ASGI application\n", exc_info=True)

        self.assertIn("Traceback", stream.getvalue())
        self.assertIn("RuntimeError: boom", stream.getvalue())


class ForcedShutdownTests(unittest.IsolatedAsyncioTestCase):
    async def test_forced_shutdown_prints_no_traceback(self) -> None:
        app = create_app(settings=settings_for("nvidia"), transport=blocking_transport())

        stream = io.StringIO()
        handler = logging.StreamHandler(stream)
        handler.setFormatter(logging.Formatter("%(levelname)s %(message)s"))
        logger = logging.getLogger("uvicorn.error")
        logger.addHandler(handler)
        self.addCleanup(logger.removeHandler, handler)

        server = uvicorn.Server(
            uvicorn.Config(
                app,
                host="127.0.0.1",
                port=0,
                log_config=None,
                lifespan="on",
                timeout_graceful_shutdown=1,
            )
        )
        serve_task = asyncio.create_task(server.serve())
        self.addAsyncCleanup(self._drain, serve_task)
        while not server.started:
            await asyncio.sleep(0.01)
        port = server.servers[0].sockets[0].getsockname()[1]

        async with httpx.AsyncClient(timeout=30) as client:
            request_task = asyncio.create_task(
                client.post(
                    f"http://127.0.0.1:{port}/v1/chat/completions",
                    json={
                        "model": "auto",
                        "messages": [{"role": "user", "content": "hola"}],
                        "stream": True,
                    },
                )
            )
            # Deja que el request llegue al upstream bloqueado y vence el
            # presupuesto de cierre: uvicorn cancela las tareas en vuelo.
            await asyncio.sleep(0.3)
            server.should_exit = True
            await serve_task

        request_task.cancel()
        await asyncio.gather(request_task, return_exceptions=True)

        output = stream.getvalue()
        self.assertNotIn("Traceback", output)
        self.assertNotIn("CancelledError", output)
        self.assertNotIn("Exception in ASGI application", output)

    async def _drain(self, serve_task: asyncio.Task) -> None:
        if not serve_task.done():
            serve_task.cancel()
        await asyncio.gather(serve_task, return_exceptions=True)


if __name__ == "__main__":
    unittest.main()
