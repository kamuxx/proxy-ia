"""Fase 6: politica ``balanced`` con pesos por proveedor.

Contrato que fijan estas pruebas (docs/ROUTER_PLAN.md 6.2 y 6.3):

1. ``WeightedCycle`` reparte en un ciclo completo exactamente el peso pedido y
   nunca repite proveedor dos veces seguidas (si repitiera, dos sesiones nuevas
   seguidas gastarian la misma cuota).
2. ``balanced`` reparte **sesiones nuevas**, no turnos: dos conversaciones
   distintas pueden caer en proveedores distintos, pero una conversacion ya
   enrutada no migra nunca (romper el prefijo cacheable cuesta dinero).
3. El ciclo no incluye proveedores sin clave: si no hay clave no hay ruta.
4. La configuracion valida ``ROUTER_POLICY=balanced`` y rechaza pesos vacios,
   negativos o con proveedores que no estan en ``ROUTER_PROVIDERS``.
"""

from __future__ import annotations

import unittest
from collections import Counter

import httpx
from httpx import ASGITransport, AsyncClient, MockTransport

from ai_router.affinity import WeightedCycle
from ai_router.app import create_app
from ai_router.config import load_settings
from ai_router.types import AppSettings, ProviderConfig

BASE_ENV = {"NVIDIA_API_KEY": "k-nvidia"}


def provider_config(name: str, api_key: str = "test-key") -> ProviderConfig:
    return ProviderConfig(
        name=name,
        api_key=api_key,
        url=f"https://{name}.test/chat/completions",
        model=f"{name}-model",
        max_retries=1,
    )


def balanced_settings(
    weights: tuple[tuple[str, int], ...],
    names: tuple[str, ...] = ("nvidia", "deepseek", "google"),
    keyless: tuple[str, ...] = (),
) -> AppSettings:
    providers = {
        name: provider_config(name, "" if name in keyless else "test-key")
        for name in ("nvidia", "deepseek", "google")
    }
    return AppSettings(
        nvidia=providers["nvidia"],
        deepseek=providers["deepseek"],
        google=providers["google"],
        router_providers=names,
        router_policy="balanced",
        router_weights=weights,
        router_max_total_attempts=len(names),
    )


def ok_response() -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "id": "chatcmpl-test",
            "choices": [{"message": {"role": "assistant", "content": "ok"}}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1},
        },
    )


class WeightedCycleTests(unittest.TestCase):
    def test_full_cycle_repeats_each_provider_exactly_its_weight(self) -> None:
        cycle = WeightedCycle({"nvidia": 4, "deepseek": 4, "google": 2})

        picks = [cycle.next() for _ in range(len(cycle))]

        self.assertEqual(len(cycle), 10)
        self.assertEqual(Counter(picks), {"nvidia": 4, "deepseek": 4, "google": 2})

    def test_consecutive_picks_never_repeat_a_provider(self) -> None:
        cycle = WeightedCycle({"nvidia": 4, "deepseek": 4, "google": 2})

        picks = [cycle.next() for _ in range(len(cycle))]

        repeats = [pair for pair in zip(picks, picks[1:]) if pair[0] == pair[1]]
        self.assertEqual(repeats, [])

    def test_cycle_wraps_around_without_losing_the_pattern(self) -> None:
        cycle = WeightedCycle({"nvidia": 3, "deepseek": 3})

        first = [cycle.next() for _ in range(len(cycle))]
        second = [cycle.next() for _ in range(len(cycle))]

        self.assertEqual(first, second)

    def test_disallowed_providers_are_skipped(self) -> None:
        cycle = WeightedCycle({"nvidia": 2, "deepseek": 2})

        picks = [cycle.next(["deepseek"]) for _ in range(3)]

        self.assertEqual(picks, ["deepseek", "deepseek", "deepseek"])

    def test_returns_none_when_no_provider_is_allowed(self) -> None:
        cycle = WeightedCycle({"nvidia": 2, "deepseek": 2})

        self.assertIsNone(cycle.next(["google"]))

    def test_rejects_empty_and_non_positive_weights(self) -> None:
        with self.assertRaises(ValueError):
            WeightedCycle({})
        with self.assertRaises(ValueError):
            WeightedCycle({"nvidia": 0})


class BalancedPolicyTests(unittest.IsolatedAsyncioTestCase):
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

    async def post(self, client: AsyncClient, text: str, session: str = ""):
        headers = {"X-Session-ID": session} if session else {}
        return await client.post(
            "/v1/chat/completions",
            json={"model": "auto", "messages": [{"role": "user", "content": text}]},
            headers=headers,
        )

    async def test_new_sessions_are_spread_across_providers(self) -> None:
        app = create_app(
            balanced_settings((("nvidia", 1), ("deepseek", 1))),
            transport=MockTransport(self.handler),
        )
        client = await self.make_client(app)

        first = await self.post(client, "conversacion-uno")
        second = await self.post(client, "conversacion-dos")

        self.assertEqual(first.status_code, 200)
        self.assertEqual(second.status_code, 200)
        self.assertEqual(self.hosts, ["nvidia.test", "deepseek.test"])

    async def test_a_session_never_migrates_between_turns(self) -> None:
        app = create_app(
            balanced_settings((("nvidia", 1), ("deepseek", 1))),
            transport=MockTransport(self.handler),
        )
        client = await self.make_client(app)

        for _ in range(3):
            response = await self.post(client, "misma-conversacion", session="s-1")
            self.assertEqual(response.status_code, 200)

        # Tres turnos, un solo proveedor: migrar romperia el KV cache.
        self.assertEqual(self.hosts, ["nvidia.test", "nvidia.test", "nvidia.test"])

    async def test_providers_without_api_key_stay_out_of_the_cycle(self) -> None:
        app = create_app(
            balanced_settings(
                (("nvidia", 1), ("deepseek", 1), ("google", 2)),
                keyless=("google",),
            ),
            transport=MockTransport(self.handler),
        )
        client = await self.make_client(app)

        for index in range(6):
            response = await self.post(client, f"sesion-{index}")
            self.assertEqual(response.status_code, 200)

        self.assertNotIn("google.test", self.hosts)
        self.assertEqual(set(self.hosts), {"nvidia.test", "deepseek.test"})


class BreakerCounterTests(unittest.IsolatedAsyncioTestCase):
    """Contrato de observabilidad de la fase 6 (docs/ROUTER_PLAN.md 6.3).

    Sin estos contadores no se puede responder la pregunta operativa del
    breaker: "cuantas veces se abrio y cuantas peticiones evitamos por ello".
    """

    async def asyncSetUp(self) -> None:
        self.clients: list[AsyncClient] = []
        self.lifespans = []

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

    async def test_a_trip_is_counted_once_per_opening(self) -> None:
        app = create_app(
            balanced_settings((("nvidia", 1),)),
            transport=MockTransport(lambda _: ok_response()),
        )
        client = await self.make_client(app)
        breaker = app.state.circuit_breaker

        for _ in range(app.state.settings.router_breaker_failures):
            breaker.record("nvidia", "failure")

        providers = app.state.metrics.snapshot()["providers"]
        # Solo la ultima falla cruza el umbral; las anteriores no son trips.
        self.assertEqual(providers["nvidia"]["breaker_trips"], 1)

    async def test_skips_are_counted_when_an_open_provider_is_avoided(self) -> None:
        settings = balanced_settings((("nvidia", 1), ("deepseek", 1)))
        app = create_app(settings, transport=MockTransport(lambda _: ok_response()))
        client = await self.make_client(app)
        breaker = app.state.circuit_breaker
        for _ in range(app.state.settings.router_breaker_failures):
            breaker.record("nvidia", "failure")

        response = await client.post(
            "/v1/chat/completions",
            json={"model": "auto", "messages": [{"role": "user", "content": "hola"}]},
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(app.state.metrics.snapshot()["breaker_skips"], 1)

    async def test_success_after_a_trip_does_not_add_trips_or_skips(self) -> None:
        app = create_app(
            balanced_settings((("nvidia", 1),)),
            transport=MockTransport(lambda _: ok_response()),
        )
        client = await self.make_client(app)

        response = await client.post(
            "/v1/chat/completions",
            json={"model": "auto", "messages": [{"role": "user", "content": "hola"}]},
        )

        self.assertEqual(response.status_code, 200)
        snapshot = app.state.metrics.snapshot()
        self.assertEqual(snapshot["breaker_skips"], 0)
        self.assertEqual(snapshot["providers"]["nvidia"]["breaker_trips"], 0)


class BalancedConfigTests(unittest.TestCase):
    def test_balanced_policy_is_accepted(self) -> None:
        settings = load_settings({**BASE_ENV, "ROUTER_POLICY": "balanced"})

        self.assertEqual(settings.router_policy, "balanced")

    def test_weights_are_parsed_in_order(self) -> None:
        settings = load_settings(
            {
                **BASE_ENV,
                "ROUTER_POLICY": "balanced",
                "ROUTER_WEIGHTS": "nvidia=4,deepseek=4,google=2",
            }
        )

        self.assertEqual(
            settings.router_weights,
            (("nvidia", 4), ("deepseek", 4), ("google", 2)),
        )

    def test_empty_weights_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            load_settings({**BASE_ENV, "ROUTER_WEIGHTS": " , "})

    def test_negative_weight_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            load_settings({**BASE_ENV, "ROUTER_WEIGHTS": "nvidia=-1"})

    def test_unregistered_provider_weight_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            load_settings({**BASE_ENV, "ROUTER_WEIGHTS": "openai=3"})

    def test_unknown_policy_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            load_settings({**BASE_ENV, "ROUTER_POLICY": "round-robin"})


if __name__ == "__main__":
    unittest.main()
