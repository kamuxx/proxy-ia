"""Offline contract tests for Phase 3: affinity, auto routing and failover.

Run from the project root:
    .venv\\Scripts\\python.exe -m unittest discover -s test -p test_phase3_router.py -v

All upstream traffic uses httpx.MockTransport. No real key or network is used.
"""

import gzip
import json
import unittest
from contextlib import asynccontextmanager
from dataclasses import replace

import httpx

from ai_router.affinity import RouteAffinity, conversation_fingerprint
from ai_router.app import create_app
from ai_router.config import load_settings
from ai_router.providers.base import ProviderConfigurationError
from ai_router.providers.registry import select_model

SECRETS = {
    "nvidia": "phase3-nvidia-fake-key",
    "deepseek": "phase3-deepseek-fake-key",
    "google": "phase3-google-fake-key",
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
        "ROUTER_AFFINITY_ENTRIES": "3",
    }
    env.update(overrides)
    return load_settings(env)


class ConfigurationTests(unittest.TestCase):
    def test_loads_ordered_router_policy_and_bounded_affinity_settings(self):
        settings = settings_for_test(
            ROUTER_PROVIDERS="google, deepseek,nvidia",
            ROUTER_MAX_TOTAL_ATTEMPTS="2",
        )

        self.assertEqual(settings.router_providers, ("google", "deepseek", "nvidia"))
        self.assertEqual(settings.router_policy, "auto-cache")
        self.assertEqual(settings.router_max_total_attempts, 2)
        self.assertEqual(settings.router_affinity_ttl_seconds, 60)
        self.assertEqual(settings.router_affinity_entries, 3)

    def test_rejects_unknown_provider_or_unsupported_policy(self):
        with self.assertRaisesRegex(ValueError, "ROUTER_PROVIDERS"):
            settings_for_test(ROUTER_PROVIDERS="nvidia,unknown")
        with self.assertRaisesRegex(ValueError, "ROUTER_POLICY"):
            settings_for_test(ROUTER_POLICY="round-robin")
        with self.assertRaisesRegex(ValueError, "ROUTER_MAX_TOTAL_ATTEMPTS"):
            settings_for_test(ROUTER_MAX_TOTAL_ATTEMPTS="4")


class FingerprintAndAffinityTests(unittest.TestCase):
    def test_fingerprint_uses_stable_prefix_and_ignores_latest_user_message(self):
        tools = [
            {"type": "function", "function": {"name": "second", "parameters": {}}},
            {"type": "function", "function": {"name": "first", "parameters": {}}},
        ]
        payload = {
            "messages": [{"role": "system", "content": "reglas privadas"}],
            "tools": tools,
            "reasoning_effort": "high",
            "summary": "resumen estable",
        }
        original = conversation_fingerprint(payload)

        self.assertEqual(
            original,
            conversation_fingerprint(
                payload | {"messages": payload["messages"] + [{"role": "user", "content": "uno"}]}
            ),
        )
        self.assertEqual(
            original,
            conversation_fingerprint(payload | {"tools": list(reversed(tools))}),
        )
        self.assertNotEqual(original, conversation_fingerprint(payload | {"reasoning_effort": "low"}))
        self.assertEqual(len(original), 64)
        self.assertNotIn("reglas privadas", original)

    def test_affinity_expires_entries_and_rejects_session_id_collisions(self):
        now = [100.0]
        affinity = RouteAffinity(max_entries=3, ttl_seconds=10, clock=lambda: now[0])
        affinity.remember("same-id", "prefix-a", "nvidia", "model-a")
        now[0] += 1
        affinity.remember("same-id", "prefix-b", "google", "model-b")

        self.assertIsNone(affinity.get("same-id", "prefix-a"))
        self.assertEqual(
            affinity.get("same-id", "prefix-b"), ("google", "model-b")
        )
        now[0] += 11
        self.assertIsNone(affinity.get("same-id", "prefix-b"))

    def test_affinity_is_lru_and_bounded(self):
        affinity = RouteAffinity(max_entries=2, ttl_seconds=60, clock=lambda: 1.0)
        affinity.remember("a", "prefix", "nvidia", "model-a")
        affinity.remember("b", "prefix", "google", "model-b")
        self.assertIsNotNone(affinity.get("a", "prefix"))
        affinity.remember("c", "prefix", "deepseek", "model-c")

        self.assertEqual(len(affinity), 2)
        self.assertIsNone(affinity.get("b", "prefix"))
        self.assertIsNotNone(affinity.get("a", "prefix"))
        self.assertIsNotNone(affinity.get("c", "prefix"))


class SelectionTests(unittest.TestCase):
    def test_auto_uses_first_configured_provider_then_reuses_affinity(self):
        settings = settings_for_test(ROUTER_PROVIDERS="google,nvidia")
        affinity = RouteAffinity(max_entries=3, ttl_seconds=60, clock=lambda: 1.0)

        self.assertEqual(
            select_model("auto", settings, affinity, "session", "prefix"),
            ("google", "gemini-test-model"),
        )
        affinity.remember("session", "prefix", "google", "gemini-test-model")
        self.assertEqual(
            select_model("auto", settings, affinity, "session", "prefix"),
            ("google", "gemini-test-model"),
        )
        settings = replace(settings, google=replace(settings.google, api_key=""))
        self.assertEqual(
            select_model("auto", settings, affinity, "session", "prefix"),
            ("nvidia", "moonshotai/kimi-k3.1-pro"),
        )

    def test_explicit_selection_does_not_replace_automatic_affinity(self):
        settings = settings_for_test()
        affinity = RouteAffinity(max_entries=3, ttl_seconds=60, clock=lambda: 1.0)
        affinity.remember("session", "prefix", "google", "gemini-test-model")

        self.assertEqual(
            select_model("deepseek/deepseek-flash", settings, affinity, "other", "prefix"),
            ("deepseek", "deepseek-flash"),
        )
        self.assertEqual(
            select_model("auto", settings, affinity, "session", "prefix"),
            ("google", "gemini-test-model"),
        )

    def test_auto_without_configured_providers_is_a_configuration_error(self):
        settings = settings_for_test(
            NVIDIA_API_KEY="", DEEPSEEK_API_KEY="", GOOGLE_API_KEY=""
        )
        with self.assertRaises(ProviderConfigurationError):
            select_model(
                "auto",
                settings,
                RouteAffinity(max_entries=3, ttl_seconds=60, clock=lambda: 1.0),
                "session",
                "prefix",
            )


class ApplicationAffinityTests(unittest.IsolatedAsyncioTestCase):
    @asynccontextmanager
    async def client_for(self, handler, settings=None):
        app = create_app(
            settings=settings or settings_for_test(),
            transport=httpx.MockTransport(handler),
        )
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://proxy.test"
            ) as client:
                yield client, app

    async def test_auto_keeps_provider_across_turns_and_explicit_model_takes_precedence(self):
        requests = []

        def handler(request):
            requests.append(request)
            return httpx.Response(200, json={"id": request.url.host, "choices": []})

        async with self.client_for(handler) as (client, app):
            for content in ("primera pregunta", "segunda pregunta"):
                response = await client.post(
                    "/v1/chat/completions",
                    json={
                        "model": "auto",
                        "messages": [
                            {"role": "system", "content": "instrucciones"},
                            {"role": "user", "content": content},
                        ],
                    },
                    # Since phase 9 the header is the only session identity; the
                    # configured order alone decides for stateless requests.
                    headers={"X-Session-ID": "route-1"},
                )
                self.assertEqual(response.status_code, 200)
            explicit = await client.post(
                "/v1/chat/completions",
                json={"model": "deepseek/deepseek-flash", "messages": []},
            )

        self.assertEqual(explicit.status_code, 200)
        self.assertEqual([request.url.host for request in requests], ["nvidia.test"] * 2 + ["deepseek.test"])
        self.assertEqual(json.loads(requests[1].content)["messages"][-1]["content"], "segunda pregunta")
        self.assertEqual(len(app.state.route_affinity), 1)


class FailoverTests(unittest.IsolatedAsyncioTestCase):
    client_for = ApplicationAffinityTests.client_for

    async def test_auto_fails_over_with_original_payload_and_remembers_success(self):
        requests = []
        original_payload = {
            "model": "auto",
            "messages": [{"role": "system", "content": "estable"}, {"role": "user", "content": "hola"}],
            "temperature": 0.4,
        }

        def handler(request):
            requests.append(request)
            if request.url.host != "google.test":
                return httpx.Response(429, json={"error": {"message": "busy"}})
            return httpx.Response(200, json={"id": "google-success", "choices": []})

        async with self.client_for(handler) as (client, app):
            response = await client.post(
                "/v1/chat/completions", json=original_payload, headers={"X-Session-ID": "route-1"}
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual([request.url.host for request in requests], ["nvidia.test", "deepseek.test", "google.test"])
        self.assertEqual(original_payload["model"], "auto")
        for request in requests:
            sent = json.loads(request.content)
            self.assertEqual(sent["messages"], original_payload["messages"])
            self.assertEqual(sent["temperature"], 0.4)
        self.assertEqual(
            app.state.route_affinity.get(
                "route-1", conversation_fingerprint(original_payload)
            ),
            ("google", "gemini-test-model"),
        )

    async def test_global_budget_is_three_and_explicit_models_do_not_fail_over(self):
        calls = []

        def handler(request):
            calls.append(request.url.host)
            return httpx.Response(503, json={"error": {"message": "busy"}})

        async with self.client_for(handler) as (client, _app):
            automatic = await client.post(
                "/v1/chat/completions", json={"model": "auto", "messages": []}
            )
            explicit = await client.post(
                "/v1/chat/completions",
                # Prefijo explicito obligatorio: sin prefijo el nombre se trata
                # como `auto` y si haria failover (contrato de la Fase 9).
                json={"model": "nvidia/moonshotai/kimi-k3.1-pro", "messages": []},
            )

        self.assertEqual(automatic.status_code, 503)
        self.assertEqual(explicit.status_code, 503)
        self.assertEqual(calls, ["nvidia.test", "deepseek.test", "google.test", "nvidia.test"])

    async def test_reduced_global_budget_stops_before_third_provider(self):
        calls = []

        def handler(request):
            calls.append(request.url.host)
            return httpx.Response(503, json={"error": {"message": "busy"}})

        settings = settings_for_test(ROUTER_MAX_TOTAL_ATTEMPTS="2")
        async with self.client_for(handler, settings) as (client, _app):
            response = await client.post(
                "/v1/chat/completions", json={"model": "auto", "messages": []}
            )

        self.assertEqual(response.status_code, 503)
        self.assertEqual(calls, ["nvidia.test", "deepseek.test"])

    async def test_streaming_can_fail_over_before_the_first_byte(self):
        calls = []

        def handler(request):
            calls.append(request.url.host)
            if request.url.host == "nvidia.test":
                return httpx.Response(429, json={"error": {"message": "busy"}})
            return httpx.Response(
                200,
                headers={"Content-Type": "text/event-stream"},
                content=b'data: {"id":"deepseek-stream"}\n\ndata: [DONE]\n\n',
            )

        async with self.client_for(handler) as (client, _app):
            response = await client.post(
                "/v1/chat/completions", json={"model": "auto", "messages": [], "stream": True}
            )

        self.assertEqual(response.status_code, 200)
        self.assertIn("deepseek-stream", response.text)
        self.assertEqual(calls, ["nvidia.test", "deepseek.test"])

    async def test_streaming_body_is_decoded_not_forwarded_as_gzip(self):
        # A real upstream may gzip the SSE stream. The router emits its own
        # headers (without Content-Encoding), so it must hand the client decoded
        # bytes; forwarding ``aiter_raw`` output gave the client binary gzip and
        # the OpenAI client reported "Response contained no choices".
        sse = b'data: {"id":"gzip-stream"}\n\ndata: [DONE]\n\n'

        class GzipStream(httpx.AsyncByteStream):
            async def __aiter__(self):
                yield gzip.compress(sse)

        def handler(request):
            return httpx.Response(
                200,
                headers={
                    "Content-Type": "text/event-stream",
                    "Content-Encoding": "gzip",
                },
                stream=GzipStream(),
            )

        async with self.client_for(handler) as (client, _app):
            response = await client.post(
                "/v1/chat/completions",
                json={"model": "auto", "messages": [], "stream": True},
            )

        self.assertEqual(response.status_code, 200)
        self.assertIn("gzip-stream", response.text)
        self.assertNotIn("Content-Encoding", response.headers)

    async def test_stream_interruption_never_retries_another_provider(self):
        calls = []

        class BrokenStream(httpx.AsyncByteStream):
            async def __aiter__(self):
                yield b'data: {"id":"started"}\n\n'
                raise httpx.ReadError("connection lost")

        def handler(request):
            calls.append(request.url.host)
            return httpx.Response(
                200, headers={"Content-Type": "text/event-stream"}, stream=BrokenStream()
            )

        async with self.client_for(handler) as (client, _app):
            response = await client.post(
                "/v1/chat/completions", json={"model": "auto", "messages": [], "stream": True}
            )

        self.assertEqual(response.status_code, 200)
        self.assertIn("started", response.text)
        self.assertIn("stream_error", response.text)
        self.assertEqual(calls, ["nvidia.test"])


if __name__ == "__main__":
    unittest.main()
