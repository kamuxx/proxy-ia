"""Fase 6: el router respeta el breaker y hace fail-open sin caerse.

Estas pruebas usan httpx.MockTransport: no consumen saldo ni necesitan claves.

Contrato que fijan:
1. Un proveedor con el breaker abierto se salta en ``auto``.
2. Si todos estan abiertos, se intenta igual (fail-open): un breaker nunca debe
   apagar el servicio entero.
3. La afinidad de sesion no resucita a un proveedor abierto (si no, el KV cache
   nos empujaria de vuelta al proveedor caido).
4. Un modelo explicito (``nvidia/...``) no lo filtra el breaker, pero su
   resultado si se registra: el breaker aprende incluso de rutas directas.
"""

from __future__ import annotations

import unittest
from dataclasses import replace

import httpx
from httpx import ASGITransport, AsyncClient, MockTransport

from ai_router.app import create_app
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


def open_breaker(app, provider: str) -> None:
    """Abre el breaker por la via publica en vez de tocar su estado interno."""
    breaker = app.state.circuit_breaker
    for _ in range(app.state.settings.router_breaker_failures):
        breaker.record(provider, "failure")


def ok_response() -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "id": "chatcmpl-test",
            "choices": [{"message": {"role": "assistant", "content": "ok"}}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1},
        },
    )


class BreakerAwareDispatchTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.clients: list[AsyncClient] = []
        self.lifespans = []
        self.hosts: list[str] = []

    async def asyncTearDown(self) -> None:
        for client in self.clients:
            await client.aclose()
        for lifespan in reversed(self.lifespans):
            await lifespan.__aexit__(None, None, None)

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.hosts.append(request.url.host)
        return ok_response()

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

    async def test_open_provider_is_skipped_for_auto(self) -> None:
        app = create_app(
            settings_for("nvidia", "deepseek"), transport=MockTransport(self.handler)
        )
        open_breaker(app, "nvidia")
        self.assertEqual(app.state.circuit_breaker.state("nvidia"), "open")

        client = await self.make_client(app)
        response = await client.post(
            "/v1/chat/completions", json={"model": "auto", "messages": []}
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(self.hosts, ["deepseek.test"])

    async def test_fail_open_keeps_routing_when_every_provider_is_open(self) -> None:
        app = create_app(settings_for("nvidia"), transport=MockTransport(self.handler))
        open_breaker(app, "nvidia")

        client = await self.make_client(app)
        response = await client.post(
            "/v1/chat/completions", json={"model": "auto", "messages": []}
        )

        # Fail-open: pese al breaker abierto, la peticion se intenta.
        self.assertEqual(response.status_code, 200)
        self.assertEqual(self.hosts, ["nvidia.test"])

    async def test_affinity_does_not_resurrect_an_open_provider(self) -> None:
        app = create_app(
            settings_for("nvidia", "deepseek"), transport=MockTransport(self.handler)
        )
        client = await self.make_client(app)
        headers = {"X-Session-ID": "sesion-fija"}

        first = await client.post(
            "/v1/chat/completions",
            json={"model": "auto", "messages": []},
            headers=headers,
        )
        self.assertEqual(first.status_code, 200)
        self.assertEqual(self.hosts, ["nvidia.test"])

        open_breaker(app, "nvidia")
        self.hosts.clear()

        second = await client.post(
            "/v1/chat/completions",
            json={"model": "auto", "messages": []},
            headers=headers,
        )

        self.assertEqual(second.status_code, 200)
        self.assertEqual(self.hosts, ["deepseek.test"])

    async def test_explicit_model_bypasses_the_breaker(self) -> None:
        app = create_app(
            settings_for("nvidia", "deepseek"), transport=MockTransport(self.handler)
        )
        open_breaker(app, "nvidia")

        client = await self.make_client(app)
        response = await client.post(
            "/v1/chat/completions", json={"model": "nvidia/nvidia-model", "messages": []}
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(self.hosts, ["nvidia.test"])

    async def test_upstream_failure_is_recorded_in_the_breaker(self) -> None:
        def failing(request: httpx.Request) -> httpx.Response:
            self.hosts.append(request.url.host)
            return httpx.Response(500, json={"error": {"message": "boom"}})

        app = create_app(settings_for("nvidia"), transport=MockTransport(failing))
        client = await self.make_client(app)

        response = await client.post(
            "/v1/chat/completions", json={"model": "auto", "messages": []}
        )

        self.assertEqual(response.status_code, 500)
        snapshot = app.state.circuit_breaker.snapshot()
        self.assertEqual(snapshot["nvidia"]["consecutive_failures"], 1)

    async def test_internal_retries_count_as_a_single_breaker_failure(self) -> None:
        """Los reintentos internos son UN resultado para el breaker.

        ``send_upstream`` reintenta hasta ``max_retries`` veces dentro del mismo
        lote. Si cada intento reportara su propio fallo, un proveedor con
        ``max_retries=3`` abriria el circuito tras un solo request y el router
        perderia un proveedor que solo estaba teniendo un mal segundo.
        """

        def always_503(request: httpx.Request) -> httpx.Response:
            self.hosts.append(request.url.host)
            # Retry-After: 0 mantiene la prueba rapida sin alterar la logica
            # de reintentos: el router respeta la cabecera del upstream.
            return httpx.Response(
                503, json={"error": {"message": "boom"}}, headers={"Retry-After": "0"}
            )

        settings = settings_for("nvidia")
        settings = replace(
            settings,
            nvidia=replace(settings.nvidia, max_retries=2),
            # El presupuesto total se comparte entre proveedores y acota los
            # reintentos; con 1 el router recortaria el lote a un solo intento.
            router_max_total_attempts=4,
        )
        app = create_app(settings, transport=MockTransport(always_503))
        client = await self.make_client(app)

        response = await client.post(
            "/v1/chat/completions", json={"model": "auto", "messages": []}
        )

        # Dos intentos reales contra el mismo proveedor...
        self.assertEqual(len(self.hosts), 2)
        self.assertEqual(self.hosts, ["nvidia.test", "nvidia.test"])
        self.assertEqual(response.status_code, 503)
        # ...pero un unico fallo contabilizado por el breaker.
        snapshot = app.state.circuit_breaker.snapshot()
        self.assertEqual(snapshot["nvidia"]["consecutive_failures"], 1)
