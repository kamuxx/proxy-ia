"""Fase 6: los contadores y /health deben distinguir cancelacion de fallo.

Por que existe este archivo
---------------------------
`Outcome` ya tiene tres valores y el breaker ya los usa. Pero las metricas
siguen recibiendo un `bool` (`metrics.finish(name, outcome == "success", ...)`),
asi que un cliente que cierra la pestana suma a `failures` y a `stream_errors`.
Eso hace que el panel de salud mienta justo cuando hay trafico real.

Y `/health` todavia no publica el estado del breaker: sin eso, no hay forma de
saber desde fuera por que el router esta evitando un proveedor.

Estas pruebas describen el contrato esperado y fallan contra el codigo actual.
"""

from __future__ import annotations

import json
import unittest

import httpx
from httpx import MockTransport

from ai_router.app import create_app
from ai_router.metrics import MetricsStore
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


class CancelledCounterTests(unittest.TestCase):
    def test_cancelled_outcome_has_its_own_counter(self) -> None:
        """Un corte de cliente no puede disfrazarse de fallo del proveedor.

        Si `cancelled` cae en `failures`, tres pestanas cerradas abren el
        breaker y el router se queda sin proveedores sanos.
        """
        store = MetricsStore(["nvidia"])
        store.start("nvidia", stream=True)

        store.finish("nvidia", "cancelled", stream=True)

        provider = store.snapshot()["providers"]["nvidia"]
        self.assertEqual(provider["cancelled"], 1)
        self.assertEqual(provider["failures"], 0)
        self.assertEqual(provider["stream_errors"], 0)
        self.assertEqual(provider["successes"], 0)
        self.assertEqual(provider["attempts"], 1)

    def test_failure_still_counts_as_failure(self) -> None:
        """El arreglo no puede volverse complaciente con los fallos reales."""
        store = MetricsStore(["nvidia"])
        store.start("nvidia", stream=True)

        store.finish("nvidia", "failure", stream=True)

        provider = store.snapshot()["providers"]["nvidia"]
        self.assertEqual(provider["failures"], 1)
        self.assertEqual(provider["stream_errors"], 1)
        self.assertEqual(provider["cancelled"], 0)

    def test_success_counts_as_success(self) -> None:
        store = MetricsStore(["nvidia"])
        store.start("nvidia", stream=False)

        store.finish("nvidia", "success", stream=False)

        provider = store.snapshot()["providers"]["nvidia"]
        self.assertEqual(provider["successes"], 1)
        self.assertEqual(provider["failures"], 0)
        self.assertEqual(provider["cancelled"], 0)

    def test_every_provider_exposes_the_cancelled_key_from_the_start(self) -> None:
        """Un contador que aparece solo tras el primer corte rompe los paneles."""
        store = MetricsStore(["nvidia", "deepseek", "google"])

        providers = store.snapshot()["providers"]

        for name in ("nvidia", "deepseek", "google"):
            self.assertIn("cancelled", providers[name])
            self.assertEqual(providers[name]["cancelled"], 0)


class HealthBreakerTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.clients: list[httpx.AsyncClient] = []

    async def asyncTearDown(self) -> None:
        for client in self.clients:
            await client.aclose()

    def make_app(self):
        return create_app(
            settings_for("nvidia", "deepseek"),
            transport=MockTransport(lambda request: httpx.Response(500)),
        )

    async def get_health(self, app) -> tuple[int, dict]:
        client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app, raise_app_exceptions=False),
            base_url="http://router.test",
        )
        self.clients.append(client)
        response = await client.get("/health")
        return response.status_code, response.json()

    async def test_health_publishes_breaker_state_per_provider(self) -> None:
        """Sin esto, no se puede saber desde fuera por que se evita un proveedor."""
        app = self.make_app()

        status, body = await self.get_health(app)

        self.assertEqual(status, 200)
        self.assertIn("breakers", body)
        self.assertEqual(body["breakers"]["nvidia"]["state"], "closed")
        self.assertEqual(body["breakers"]["nvidia"]["consecutive_failures"], 0)
        self.assertIn("deepseek", body["breakers"])

    async def test_health_reports_an_open_breaker(self) -> None:
        app = self.make_app()
        breaker = app.state.circuit_breaker
        for _ in range(app.state.settings.router_breaker_failures):
            breaker.record("nvidia", "failure")

        status, body = await self.get_health(app)

        self.assertEqual(status, 200)
        self.assertEqual(body["breakers"]["nvidia"]["state"], "open")
        self.assertEqual(body["breakers"]["deepseek"]["state"], "closed")

    async def test_health_never_leaks_api_keys(self) -> None:
        """La salud es publica: no puede arrastrar credenciales al JSON."""
        app = self.make_app()

        _, body = await self.get_health(app)

        self.assertNotIn("test-key", json.dumps(body))


class MetricsBreakerTests(unittest.IsolatedAsyncioTestCase):
    """/metrics es el panel operativo: debe decir por que se evita un proveedor.

    ``/health`` responde "quien esta sano ahora"; ``/metrics`` responde "cuanto
    nos ha costado". Sin el estado del breaker en ``/metrics``, el tablero solo
    muestra contadores y hay que correlacionar dos endpoints a mano para saber
    si un trip es actual o historico.
    """

    async def asyncSetUp(self) -> None:
        self.clients: list[httpx.AsyncClient] = []

    async def asyncTearDown(self) -> None:
        for client in self.clients:
            await client.aclose()

    def make_app(self):
        return create_app(
            settings_for("nvidia", "deepseek"),
            transport=MockTransport(lambda request: httpx.Response(200, json={})),
        )

    async def get_metrics(self, app) -> tuple[int, dict]:
        client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app, raise_app_exceptions=False),
            base_url="http://router.test",
        )
        self.clients.append(client)
        response = await client.get("/metrics")
        return response.status_code, response.json()

    async def test_metrics_publishes_breaker_state_per_provider(self) -> None:
        app = self.make_app()
        breaker = app.state.circuit_breaker
        for _ in range(app.state.settings.router_breaker_failures):
            breaker.record("nvidia", "failure")

        status, body = await self.get_metrics(app)

        self.assertEqual(status, 200)
        self.assertIn("breakers", body)
        self.assertEqual(body["breakers"]["nvidia"]["state"], "open")
        self.assertEqual(body["breakers"]["deepseek"]["state"], "closed")

    async def test_metrics_counts_trips_and_skips(self) -> None:
        app = self.make_app()
        breaker = app.state.circuit_breaker
        for _ in range(app.state.settings.router_breaker_failures):
            breaker.record("nvidia", "failure")

        _, body = await self.get_metrics(app)

        # Un trip real (el breaker se abrio) y ningun skip todavia: /metrics
        # solo se ha consultado, no ha entrado ninguna peticion.
        self.assertEqual(body["providers"]["nvidia"]["breaker_trips"], 1)
        self.assertEqual(body["breaker_skips"], 0)

    async def test_metrics_never_leaks_api_keys(self) -> None:
        """El panel es consultable sin credenciales: no puede filtrar claves."""
        app = self.make_app()

        _, body = await self.get_metrics(app)

        self.assertNotIn("test-key", json.dumps(body))


if __name__ == "__main__":
    unittest.main()
