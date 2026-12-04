"""Fase 7: timeouts reales y failover efectivo.

Todas las respuestas upstream se simulan con httpx.MockTransport: cero red.
El contrato que fijan estas pruebas:

1. Un timeout nunca se reintenta contra el mismo proveedor.
2. Con ``auto``, un timeout rota al siguiente proveedor sano.
3. Cada candidato recibe al menos un intento aunque el presupuesto sea corto.
4. Un techo de reloj de pared detiene los candidatos restantes.
5. El primer byte de un stream se lee antes de responder al cliente.
6. Un silencio entre chunks es ``failure`` (abre el breaker), no ``cancelled``.
7. La respuesta final expone por que proveedor y cuantos intentos atendieron.
"""

from __future__ import annotations

import asyncio
import json
import unittest
from dataclasses import replace
from unittest.mock import AsyncMock, patch

import httpx
from fastapi.responses import StreamingResponse
from httpx import ASGITransport, AsyncClient, MockTransport

from ai_router.app import create_app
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


def settings_for(*names: str, **overrides) -> AppSettings:
    providers = {name: provider_config(name) for name in ("nvidia", "deepseek", "google")}
    overrides.setdefault("router_providers", names or ("nvidia",))
    overrides.setdefault("router_max_total_attempts", len(names) or 1)
    return AppSettings(
        nvidia=providers["nvidia"],
        deepseek=providers["deepseek"],
        google=providers["google"],
        **overrides,
    )


class FakeClock:
    """Reloj inyectable: el deadline se afirma, no se duerme."""

    def __init__(self, start: float = 1000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def ok_response() -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "id": "chatcmpl-test",
            "choices": [{"message": {"role": "assistant", "content": "ok"}}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1},
        },
    )


class SilentStream(httpx.AsyncByteStream):
    """Acepta la conexion y luego calla: el caso que cuelga un stream."""

    async def __aiter__(self):
        await asyncio.sleep(30)
        yield b"never delivered"


class OneChunkThenSilent(httpx.AsyncByteStream):
    """Entrega un chunk y despues guarda silencio (mas corto que 30s)."""

    async def __aiter__(self):
        yield b'data: {"choices":[{"delta":{"content":"a"}}]}\n\n'
        await asyncio.sleep(2)


class SseStream(httpx.AsyncByteStream):
    """Un stream SSE completo y bien comportado."""

    async def __aiter__(self):
        yield b'data: {"choices":[{"delta":{"content":"ok"}}]}\n\n'
        yield b"data: [DONE]\n\n"


class RouterTestCase(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.clients: list[AsyncClient] = []
        self.lifespans = []
        self.hosts: list[str] = []

    async def asyncTearDown(self) -> None:
        for client in self.clients:
            await client.aclose()
        for lifespan in reversed(self.lifespans):
            await lifespan.__aexit__(None, None, None)

    async def make_client(self, app) -> AsyncClient:
        lifespan = app.router.lifespan_context(app)
        await lifespan.__aenter__()
        self.lifespans.append(lifespan)
        client = AsyncClient(
            transport=ASGITransport(app=app, raise_app_exceptions=False),
            base_url="http://router.test",
        )
        self.clients.append(client)
        return client


class TimeoutFailoverTests(RouterTestCase):
    async def test_timeout_is_not_retried_in_auto(self) -> None:
        """Un ReadTimeout termina el lote de un proveedor, no lo repite.

        Con ``max_retries=3`` la implementacion anterior dormia y reintentaba
        tres veces antes de devolver 504. Eso es tiempo muerto que el failover
        nunca puede usar.
        """

        def handler(request: httpx.Request) -> httpx.Response:
            self.hosts.append(request.url.host)
            raise httpx.ReadTimeout("upstream is silent", request=request)

        settings = settings_for("nvidia", router_max_total_attempts=3)
        settings = replace(
            settings, nvidia=replace(settings.nvidia, max_retries=3)
        )
        app = create_app(settings, transport=MockTransport(handler))
        client = await self.make_client(app)

        with patch("ai_router.http.asyncio.sleep", new=AsyncMock()):
            response = await client.post(
                "/v1/chat/completions", json={"model": "auto", "messages": []}
            )

        self.assertEqual(response.status_code, 504)
        self.assertEqual(self.hosts, ["nvidia.test"])
        self.assertEqual(response.json()["error"]["type"], "upstream_timeout")

    async def test_timeout_is_not_retried_when_explicit(self) -> None:
        """La ruta explicita tampoco reintenta un timeout.

        ``attempt_budget`` es ``None`` en rutas explicitas, asi que aqui se
        ejercita el limite propio del proveedor (``max_retries=3``), no el
        presupuesto global del router.
        """

        def handler(request: httpx.Request) -> httpx.Response:
            self.hosts.append(request.url.host)
            raise httpx.ReadTimeout("upstream is silent", request=request)

        settings = settings_for("nvidia")
        settings = replace(
            settings, nvidia=replace(settings.nvidia, max_retries=3)
        )
        app = create_app(settings, transport=MockTransport(handler))
        client = await self.make_client(app)

        with patch("ai_router.http.asyncio.sleep", new=AsyncMock()):
            response = await client.post(
                "/v1/chat/completions",
                json={"model": "nvidia/nvidia-model", "messages": []},
            )

        self.assertEqual(response.status_code, 504)
        self.assertEqual(self.hosts, ["nvidia.test"])
        self.assertEqual(response.json()["error"]["type"], "upstream_timeout")

    async def test_auto_fails_over_on_timeout(self) -> None:
        """Un 504 en ``auto`` rota al siguiente proveedor en vez de terminar."""

        def handler(request: httpx.Request) -> httpx.Response:
            self.hosts.append(request.url.host)
            if request.url.host == "nvidia.test":
                raise httpx.ReadTimeout("upstream is silent", request=request)
            return ok_response()

        settings = settings_for("nvidia", "deepseek")
        app = create_app(settings, transport=MockTransport(handler))
        client = await self.make_client(app)

        response = await client.post(
            "/v1/chat/completions", json={"model": "auto", "messages": []}
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(self.hosts, ["nvidia.test", "deepseek.test"])
        self.assertEqual(response.headers["x-router-failover"], "true")

    async def test_each_candidate_gets_at_least_one_attempt(self) -> None:
        """Con presupuesto 3 y tres proveedores, ninguno se queda sin turno.

        La implementacion anterior sumaba ``min(max_retries, remaining)`` al
        primer candidato, agotaba el presupuesto y el ``break`` impedia llegar
        a los otros dos: el failover jamas ocurria.
        """

        def always_503(request: httpx.Request) -> httpx.Response:
            self.hosts.append(request.url.host)
            return httpx.Response(
                503, json={"error": {"message": "boom"}}, headers={"Retry-After": "0"}
            )

        settings = settings_for("nvidia", "deepseek", "google")
        settings = replace(
            settings,
            nvidia=replace(settings.nvidia, max_retries=3),
            deepseek=replace(settings.deepseek, max_retries=3),
            google=replace(settings.google, max_retries=3),
        )
        app = create_app(settings, transport=MockTransport(always_503))
        client = await self.make_client(app)

        response = await client.post(
            "/v1/chat/completions", json={"model": "auto", "messages": []}
        )

        self.assertEqual(response.status_code, 503)
        self.assertEqual(
            self.hosts, ["nvidia.test", "deepseek.test", "google.test"]
        )

    async def test_deadline_stops_further_candidates(self) -> None:
        """Agotado el techo de reloj, no se arranca otro candidato.

        El reloj es inyectable (igual que en ``CircuitBreaker`` y
        ``RouteAffinity``) para medir el corte sin dormir la prueba.
        """
        clock = FakeClock()

        def always_503(request: httpx.Request) -> httpx.Response:
            self.hosts.append(request.url.host)
            clock.advance(30.0)
            return httpx.Response(
                503, json={"error": {"message": "boom"}}, headers={"Retry-After": "0"}
            )

        settings = settings_for(
            "nvidia", "deepseek", "google", router_request_deadline_seconds=50.0
        )
        app = create_app(
            settings, transport=MockTransport(always_503), clock=clock
        )
        client = await self.make_client(app)

        response = await client.post(
            "/v1/chat/completions", json={"model": "auto", "messages": []}
        )

        self.assertEqual(response.status_code, 503)
        # 1000 -> nvidia (1030) -> deepseek (1060) >= 1050: google no arranca.
        self.assertEqual(self.hosts, ["nvidia.test", "deepseek.test"])

    async def test_first_byte_timeout_fails_over_before_streaming(self) -> None:
        """Si el upstream calla antes del primer byte, no se entrega un 200.

        Una vez construido el ``StreamingResponse`` el cliente ya recibio la
        cabecera y el router no puede rotar. Por eso el primer chunk se lee
        antes de devolver la respuesta.
        """
        stream = SilentStream()

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                stream=stream,
                request=request,
            )

        adapter = DeepSeekAdapter(
            replace(provider_config("deepseek"), first_byte_timeout=0.05)
        )
        async with httpx.AsyncClient(transport=MockTransport(handler)) as client:
            result = await send_upstream(
                adapter,
                {"model": "deepseek-model", "stream": True, "messages": []},
                client=client,
            )

        self.assertNotIsInstance(result, StreamingResponse)
        self.assertEqual(result.status_code, 504)
        self.assertEqual(
            json.loads(result.body)["error"]["type"], "upstream_timeout"
        )

    async def test_stream_gap_timeout_marks_failure_not_cancelled(self) -> None:
        """Un silencio a mitad de stream es fallo del proveedor, no del cliente.

        Si se clasificara como ``cancelled`` el breaker nunca abriria y el
        router seguiria enviando trafico a un endpoint que gotea.
        """
        stream = OneChunkThenSilent()
        completed: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                stream=stream,
                request=request,
            )

        adapter = DeepSeekAdapter(
            replace(
                provider_config("deepseek"),
                first_byte_timeout=1.0,
                stream_gap_timeout=0.05,
            )
        )
        async with httpx.AsyncClient(transport=MockTransport(handler)) as client:
            response = await send_upstream(
                adapter,
                {"model": "deepseek-model", "stream": True, "messages": []},
                client=client,
                on_complete=completed.append,
            )
            received = bytearray()
            async for chunk in response.body_iterator:
                received.extend(chunk)

        self.assertIn(b'"a"', received)
        self.assertEqual(completed, ["failure"])
        self.assertNotIn("cancelled", completed)

    async def test_traceability_headers_present(self) -> None:
        """La respuesta final dice quien atendio y cuantos intentos hicieron falta."""

        def handler(request: httpx.Request) -> httpx.Response:
            self.hosts.append(request.url.host)
            if json.loads(request.content).get("stream"):
                return httpx.Response(
                    200,
                    headers={"content-type": "text/event-stream"},
                    stream=SseStream(),
                    request=request,
                )
            return ok_response()

        settings = settings_for("deepseek")
        app = create_app(settings, transport=MockTransport(handler))
        client = await self.make_client(app)

        response = await client.post(
            "/v1/chat/completions", json={"model": "auto", "messages": []}
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["x-router-provider"], "deepseek")
        self.assertEqual(response.headers["x-router-model"], "deepseek-model")
        self.assertEqual(response.headers["x-router-attempts"], "1")
        self.assertEqual(response.headers["x-router-failover"], "false")

        streamed = await client.post(
            "/v1/chat/completions",
            json={"model": "auto", "messages": [], "stream": True},
        )

        self.assertEqual(streamed.status_code, 200)
        self.assertTrue(streamed.headers["content-type"].startswith("text/event-stream"))
        self.assertEqual(streamed.headers["x-router-provider"], "deepseek")
        self.assertEqual(streamed.headers["x-router-attempts"], "1")

    async def test_each_provider_uses_its_own_timeout_with_a_shared_client(
        self,
    ) -> None:
        """El cliente HTTP compartido no puede imponer los timeouts de NVIDIA.

        El ``AsyncClient`` se construye una vez en ``lifespan``; si el timeout
        no se aplica por request, DeepSeek y Google heredan los de NVIDIA.
        """
        seen_read_timeouts: dict[str, float] = {}

        def handler(request: httpx.Request) -> httpx.Response:
            self.hosts.append(request.url.host)
            seen_read_timeouts[request.url.host] = request.extensions["timeout"]["read"]
            if request.url.host == "nvidia.test":
                raise httpx.ReadTimeout("upstream is silent", request=request)
            return ok_response()

        settings = settings_for("nvidia", "deepseek")
        settings = replace(
            settings,
            nvidia=replace(settings.nvidia, read_timeout=111.0),
            deepseek=replace(settings.deepseek, read_timeout=222.0),
        )
        app = create_app(settings, transport=MockTransport(handler))
        client = await self.make_client(app)

        response = await client.post(
            "/v1/chat/completions", json={"model": "auto", "messages": []}
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(seen_read_timeouts["nvidia.test"], 111.0)
        self.assertEqual(seen_read_timeouts["deepseek.test"], 222.0)
