"""Fase 6: el resultado de una peticion tiene TRES estados, no dos.

Por que existe este archivo
---------------------------
En la fase 4, `on_complete` recibia un `bool`. Ese bool no distingue entre:

  * el proveedor fallo (error real que debe contar para el circuit breaker), y
  * el cliente colgo a mitad del stream (no es culpa del proveedor).

Hoy ambos casos llegan como `False`, asi que un breaker que cuente `False`
abriria el circuito por culpa de usuarios que cierran la pestana. Estas dos
pruebas describen el comportamiento que queremos y fallan contra el codigo
actual (por eso son RED). No hay codigo de produccion escrito todavia.
"""

from __future__ import annotations

import asyncio
import unittest

import httpx
from httpx import MockTransport

from ai_router.http import send_upstream
from ai_router.providers.deepseek import DeepSeekAdapter
from ai_router.types import AppSettings, ProviderConfig


def provider_config(name: str) -> ProviderConfig:
    return ProviderConfig(
        name=name,
        api_key="test-key",
        url=f"https://{name}.test/chat/completions",
        model=f"{name}-model",
        max_retries=1,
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


class GatedStream(httpx.AsyncByteStream):
    """Stream que entrega un fragmento y luego se queda colgado.

    Debe heredar de `httpx.AsyncByteStream`: httpx lo exige de forma explicita
    en `client.send` (`assert isinstance(response.stream, AsyncByteStream)`).

    El `asyncio.sleep` no es decorativo. Deja el generador *suspendido* dentro
    del `async for`, que es la situacion exacta en la que Starlette llama a
    `aclose()` cuando el cliente corta la conexion.
    """

    def __init__(
        self,
        fragments: list[bytes],
        error: Exception | None = None,
        hang: bool = False,
    ) -> None:
        self.fragments = fragments
        self.error = error
        self.hang = hang
        self.closed = False

    async def __aiter__(self):
        for fragment in self.fragments:
            yield fragment
        if self.error is not None:
            raise self.error
        if self.hang:
            await asyncio.sleep(30)

    async def aclose(self) -> None:
        self.closed = True


def sse_response(stream: httpx.AsyncByteStream) -> MockTransport:
    return MockTransport(
        lambda request: httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=stream,
            request=request,
        )
    )


class OnCompleteOutcomeTests(unittest.IsolatedAsyncioTestCase):
    async def test_client_disconnect_reports_cancelled_not_failure(self) -> None:
        """Un cliente que corta NO es un fallo del proveedor.

        Si esto devuelve "failure" o `False`, el breaker penalizaria al
        proveedor por algo que hizo el usuario, y tres pestanas cerradas
        dejarian el router sin proveedores sanos.
        """
        stream = GatedStream(
            [b'data: {"choices":[{"delta":{"content":"a"}}]}\n\n'], hang=True
        )
        adapter = DeepSeekAdapter(provider_config("deepseek"))
        completed: list[str] = []

        response = await send_upstream(
            adapter,
            {"model": "deepseek-model", "stream": True, "messages": []},
            client=httpx.AsyncClient(transport=sse_response(stream)),
            on_complete=completed.append,
        )

        iterator = response.body_iterator
        await iterator.__anext__()
        # Esto es lo que hace Starlette cuando el cliente cierra la conexion.
        await iterator.aclose()

        self.assertTrue(stream.closed, "el upstream debe cerrarse igual")
        self.assertEqual(completed, ["cancelled"])

    async def test_success_reports_success(self) -> None:
        """Un stream consumido entero es "success", no `True`.

        Si esto devuelve `True`, el breaker no puede distinguir un exito de
        un corte de cliente y el registro de salud queda inservible.
        """
        stream = GatedStream(
            [
                b'data: {"choices":[{"delta":{"content":"a"}}]}\n\n',
                b'data: {"choices":[{"delta":{"content":"b"}}]}\n\n',
            ]
        )
        adapter = DeepSeekAdapter(provider_config("deepseek"))
        completed: list[str] = []

        response = await send_upstream(
            adapter,
            {"model": "deepseek-model", "stream": True, "messages": []},
            client=httpx.AsyncClient(transport=sse_response(stream)),
            on_complete=completed.append,
        )

        received = bytearray()
        async for chunk in response.body_iterator:
            received.extend(chunk)

        self.assertIn(b'"a"', received)
        self.assertIn(b'"b"', received)
        self.assertEqual(completed, ["success"])
