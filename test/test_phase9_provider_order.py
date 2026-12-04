"""Fase 9: el orden de ``ROUTER_PROVIDERS`` se respeta en cada arranque.

Contratos fijados aqui:

1. Un proceso nuevo (reinicio del server) usa el orden que tiene la configuracion
   en ese momento, no el que tenia el proceso anterior.
2. Una conversacion sin ``X-Session-ID`` no hereda la ruta de otra conversacion
   distinta: el hash del prefijo estable no puede identificar una sesion.
3. Una conversacion con ``X-Session-ID`` conserva su proveedor mientras siga
   respondiendo, aunque otro proveedor este primero en la configuracion.

Todo el trafico va contra ``httpx.MockTransport``: sin red y sin claves reales.
"""

from __future__ import annotations

import unittest
from contextlib import asynccontextmanager

import httpx

from ai_router.app import create_app
from ai_router.config import load_settings

SECRETS = {
    "nvidia": "phase9-nvidia-fake-key",
    "deepseek": "phase9-deepseek-fake-key",
    "google": "phase9-google-fake-key",
}


def settings_for_test(**overrides):
    env = {
        "NVIDIA_API_KEY": SECRETS["nvidia"],
        "NVIDIA_URL": "https://nvidia.test/v1/chat/completions",
        "NVIDIA_MODEL": "moonshotai/kimi-k3.1-pro",
        "NVIDIA_MIN_REQUEST_INTERVAL": "0",
        "NVIDIA_MAX_RETRIES": "1",
        "DEEPSEEK_API_KEY": SECRETS["deepseek"],
        "DEEPSEEK_URL": "https://deepseek.test/v1/chat/completions",
        "DEEPSEEK_MODEL": "deepseek-flash",
        "DEEPSEEK_MIN_REQUEST_INTERVAL": "0",
        "DEEPSEEK_MAX_RETRIES": "1",
        "GOOGLE_API_KEY": SECRETS["google"],
        "GOOGLE_URL": "https://google.test/v1beta/openai/chat/completions",
        "GOOGLE_MODEL": "gemini-test-model",
        "GOOGLE_MIN_REQUEST_INTERVAL": "0",
        "GOOGLE_MAX_RETRIES": "1",
        "ROUTER_MAX_TOTAL_ATTEMPTS": "3",
        "ROUTER_AFFINITY_TTL_SECONDS": "60",
        "ROUTER_AFFINITY_ENTRIES": "8",
    }
    env.update(overrides)
    return load_settings(env)


@asynccontextmanager
async def client_for(handler, settings):
    app = create_app(settings=settings, transport=httpx.MockTransport(handler))
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://proxy.test"
        ) as client:
            yield client, app


def auto_payload(content: str) -> dict:
    return {"model": "auto", "messages": [{"role": "user", "content": content}]}


class RestartTests(unittest.IsolatedAsyncioTestCase):
    async def test_restart_honours_the_order_currently_configured(self) -> None:
        hosts: list[str] = []

        def handler(request):
            hosts.append(request.url.host)
            return httpx.Response(200, json={"id": request.url.host, "choices": []})

        # Proceso 1: la configuracion que estaba vigente antes de editar el .env.
        async with client_for(handler, settings_for_test()) as (client, _app):
            await client.post("/v1/chat/completions", json=auto_payload("antes"))

        # Proceso 2: se releyo la configuracion, con otro orden de proveedores.
        async with client_for(
            handler, settings_for_test(ROUTER_PROVIDERS="google,deepseek,nvidia")
        ) as (client, _app):
            await client.post("/v1/chat/completions", json=auto_payload("despues"))

        self.assertEqual(hosts, ["nvidia.test", "google.test"])


class StatelessConversationTests(unittest.IsolatedAsyncioTestCase):
    async def test_conversation_without_header_does_not_inherit_another_route(self) -> None:
        hosts: list[str] = []

        def handler(request):
            hosts.append(request.url.host)
            if request.url.host == "nvidia.test":
                return httpx.Response(429, json={"error": {"message": "queue full"}})
            return httpx.Response(200, json={"id": request.url.host, "choices": []})

        async with client_for(handler, settings_for_test()) as (client, app):
            first = await client.post(
                "/v1/chat/completions", json=auto_payload("primera conversacion")
            )
            second = await client.post(
                "/v1/chat/completions", json=auto_payload("otra conversacion distinta")
            )

        self.assertEqual(first.status_code, 200)
        self.assertEqual(second.status_code, 200)
        # Cada chat nuevo vuelve a empezar por el primer proveedor configurado.
        self.assertEqual(
            hosts, ["nvidia.test", "deepseek.test", "nvidia.test", "deepseek.test"]
        )
        # Sin cabecera no hay sesion que recordar.
        self.assertEqual(len(app.state.route_affinity), 0)

    async def test_session_header_keeps_the_route_while_it_answers(self) -> None:
        hosts: list[str] = []

        def handler(request):
            hosts.append(request.url.host)
            if request.url.host == "nvidia.test":
                return httpx.Response(503, json={"error": {"message": "busy"}})
            return httpx.Response(200, json={"id": request.url.host, "choices": []})

        async with client_for(handler, settings_for_test()) as (client, _app):
            for content in ("turno uno", "turno dos"):
                response = await client.post(
                    "/v1/chat/completions",
                    json=auto_payload(content),
                    headers={"X-Session-ID": "sesion-estable"},
                )
                self.assertEqual(response.status_code, 200)

        # Nvidia vuelve a fallar solo en el primer turno: el segundo va directo
        # al proveedor recordado aunque no sea el primero de la configuracion.
        self.assertEqual(
            hosts, ["nvidia.test", "deepseek.test", "deepseek.test"]
        )


class LegacyModelTests(unittest.IsolatedAsyncioTestCase):
    """Un nombre sin prefijo de proveedor no es una eleccion explicita.

    Antes se forzaba NVIDIA, lo que hacia que ``ROUTER_PROVIDERS`` fuese
    decorativo para cualquier cliente que enviara un nombre tipo
    ``org/modelo``. Ahora se resuelve como ``auto``: proveedor y modelo salen
    de la configuracion vigente, y el nombre pedido se sustituye.
    """

    async def test_unprefixed_model_follows_the_configured_order(self) -> None:
        hosts: list[str] = []

        def handler(request):
            hosts.append(request.url.host)
            return httpx.Response(200, json={"id": request.url.host, "choices": []})

        async with client_for(
            handler, settings_for_test(ROUTER_PROVIDERS="google,deepseek,nvidia")
        ) as (client, _app):
            response = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "moonshotai/kimi-k3.1-pro",
                    "messages": [{"role": "user", "content": "nombre legado"}],
                },
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(hosts, ["google.test"])
        self.assertEqual(response.headers["x-router-provider"], "google")
        self.assertEqual(response.headers["x-router-model"], "gemini-test-model")

    async def test_prefixed_model_still_forces_its_provider(self) -> None:
        hosts: list[str] = []

        def handler(request):
            hosts.append(request.url.host)
            return httpx.Response(200, json={"id": request.url.host, "choices": []})

        async with client_for(
            handler, settings_for_test(ROUTER_PROVIDERS="google,deepseek,nvidia")
        ) as (client, _app):
            response = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "nvidia/moonshotai/kimi-k3.1-pro",
                    "messages": [{"role": "user", "content": "eleccion explicita"}],
                },
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(hosts, ["nvidia.test"])
        self.assertEqual(response.headers["x-router-provider"], "nvidia")
        self.assertEqual(response.headers["x-router-model"], "moonshotai/kimi-k3.1-pro")

    async def test_unprefixed_model_fails_over_like_auto(self) -> None:
        hosts: list[str] = []

        def handler(request):
            hosts.append(request.url.host)
            if request.url.host == "google.test":
                return httpx.Response(503, json={"error": {"message": "busy"}})
            return httpx.Response(200, json={"id": request.url.host, "choices": []})

        async with client_for(
            handler, settings_for_test(ROUTER_PROVIDERS="google,deepseek,nvidia")
        ) as (client, _app):
            response = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "moonshotai/kimi-k3.1-pro",
                    "messages": [{"role": "user", "content": "failover"}],
                },
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(hosts, ["google.test", "deepseek.test"])
        self.assertEqual(response.headers["x-router-failover"], "true")


if __name__ == "__main__":
    unittest.main()
