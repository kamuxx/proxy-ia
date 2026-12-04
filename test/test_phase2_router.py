"""Offline contract tests for Phase 2: DeepSeek and Google adapters.

Run from the project root:
    .venv\\Scripts\\python.exe -m unittest discover -s test -p test_phase2_router.py -v

All upstream traffic uses httpx.MockTransport. No real key or network is used.
"""

import json
import unittest
from contextlib import asynccontextmanager
from dataclasses import replace
from unittest.mock import AsyncMock, patch

import httpx

from ai_router.app import create_app
from ai_router.config import load_settings
from ai_router.providers.base import ProviderConfigurationError
from ai_router.providers.deepseek import DeepSeekAdapter
from ai_router.providers.google import GoogleAdapter
from ai_router.providers.registry import build_provider_registry, select_direct_model

NVIDIA_SECRET = "phase2-nvidia-fake-key"
DEEPSEEK_SECRET = "phase2-deepseek-fake-key"
GOOGLE_SECRET = "phase2-google-fake-key"


def settings_for_test(max_retries=1):
    settings = load_settings(
        {
            "NVIDIA_API_KEY": NVIDIA_SECRET,
            "NVIDIA_URL": "https://nvidia.test/v1/chat/completions",
            "NVIDIA_MODEL": "moonshotai/kimi-k3.1-pro",
            "DEEPSEEK_API_KEY": DEEPSEEK_SECRET,
            "DEEPSEEK_URL": "https://deepseek.test/v1/chat/completions",
            "DEEPSEEK_MODEL": "deepseek-flash",
            "GOOGLE_API_KEY": GOOGLE_SECRET,
            "GOOGLE_URL": "https://google.test/v1beta/openai/chat/completions",
            "GOOGLE_MODEL": "gemini-test-model",
        }
    )
    providers = {
        name: replace(
            getattr(settings, name),
            min_request_interval=0.0,
            max_retries=max_retries,
        )
        for name in ("nvidia", "deepseek", "google")
    }
    return replace(settings, **providers)


class ConfigurationAndRegistryTests(unittest.TestCase):
    def test_deepseek_uses_the_official_v41_flash_model_by_default(self):
        settings = load_settings({})

        self.assertEqual(settings.deepseek.model, "deepseek-flash")

    def test_loads_all_providers_without_exposing_any_key(self):
        settings = settings_for_test()

        self.assertEqual(settings.deepseek.name, "deepseek")
        self.assertEqual(settings.deepseek.url, "https://deepseek.test/v1/chat/completions")
        self.assertEqual(settings.deepseek.model, "deepseek-flash")
        self.assertEqual(settings.google.name, "google")
        self.assertEqual(settings.google.model, "gemini-test-model")
        self.assertEqual(settings.deepseek.retry_statuses, frozenset({429, 503}))
        self.assertEqual(settings.google.retry_statuses, frozenset({429, 503}))
        self.assertIn(503, settings.nvidia.retry_statuses)
        for secret in (NVIDIA_SECRET, DEEPSEEK_SECRET, GOOGLE_SECRET):
            self.assertNotIn(secret, repr(settings))

    def test_registry_registers_adapters_and_disables_only_missing_keys(self):
        complete = build_provider_registry(settings_for_test())
        self.assertIsInstance(complete.get("deepseek"), DeepSeekAdapter)
        self.assertIsInstance(complete.get("google"), GoogleAdapter)
        self.assertEqual(complete.enabled_names(), ("nvidia", "deepseek", "google"))

        nvidia_only = build_provider_registry(
            load_settings({"NVIDIA_API_KEY": NVIDIA_SECRET})
        )
        self.assertEqual(nvidia_only.enabled_names(), ("nvidia",))
        for provider in ("deepseek", "google"):
            with self.subTest(provider=provider):
                with self.assertRaisesRegex(ProviderConfigurationError, provider):
                    nvidia_only.get(provider)

    def test_direct_model_selection_preserves_legacy_nvidia_behavior(self):
        settings = settings_for_test()

        self.assertEqual(
            select_direct_model("deepseek/deepseek-v4-pro", settings),
            ("deepseek", "deepseek-v4-pro"),
        )
        self.assertEqual(
            select_direct_model("google/gemini-custom", settings),
            ("google", "gemini-custom"),
        )
        # F9 (enmienda 2026-12-03): un nombre sin prefijo de proveedor ya no se
        # fuerza a NVIDIA. Deja de ser explicito, asi que app.py lo resuelve
        # como `auto` y se respeta ROUTER_PROVIDERS. El resolutor lo rechaza.
        with self.assertRaisesRegex(ValueError, "prefijo"):
            select_direct_model("moonshotai/kimi-k3.1-pro", settings)
        with self.assertRaisesRegex(ValueError, "modelo"):
            select_direct_model("auto", settings)
        with self.assertRaisesRegex(ValueError, "modelo"):
            select_direct_model("deepseek/", settings)


class AdapterTests(unittest.TestCase):
    def test_deepseek_preserves_openai_reasoning_fields_and_input(self):
        adapter = DeepSeekAdapter(settings_for_test().deepseek)
        original = {
            "model": "client-model",
            "top_p": 0.7,
            "reasoning_effort": "high",
            "thinking": {"type": "enabled"},
            "messages": [
                {
                    "role": "assistant",
                    "content": "",
                    "reasoning_content": "razonamiento previo",
                    "tool_calls": [],
                }
            ],
        }

        prepared = adapter.prepare_payload(original)

        self.assertEqual(prepared, original)
        self.assertIsNot(prepared, original)
        self.assertIsNot(prepared["messages"], original["messages"])
        self.assertIsNot(prepared["messages"][0], original["messages"][0])
        self.assertEqual(adapter.build_headers(False)["Authorization"], f"Bearer {DEEPSEEK_SECRET}")

    def test_google_maps_documented_reasoning_effort_without_mutating_input(self):
        adapter = GoogleAdapter(settings_for_test().google)
        original = {
            "reasoning_effort": "low",
            "extra_body": {"google": {"thinking_config": {"include_thoughts": True}}},
            "top_p": 0.8,
        }

        prepared = adapter.prepare_payload(original)

        self.assertNotIn("reasoning_effort", prepared)
        self.assertEqual(prepared["top_p"], 0.8)
        self.assertEqual(
            prepared["extra_body"]["google"]["thinking_config"],
            {"thinking_level": "low", "include_thoughts": True},
        )
        self.assertEqual(original["reasoning_effort"], "low")
        self.assertNotIn(
            "thinking_level", original["extra_body"]["google"]["thinking_config"]
        )
        self.assertNotIn(
            "extra_body", adapter.prepare_payload({"messages": []})
        )

    def test_google_explicit_thinking_configuration_wins_over_effort(self):
        adapter = GoogleAdapter(settings_for_test().google)

        prepared = adapter.prepare_payload(
            {
                "reasoning_effort": "high",
                "extra_body": {
                    "google": {"thinking_config": {"thinking_budget": 2048}}
                },
            }
        )

        self.assertNotIn("reasoning_effort", prepared)
        self.assertEqual(
            prepared["extra_body"]["google"]["thinking_config"],
            {"thinking_budget": 2048},
        )


class FragmentedStream(httpx.AsyncByteStream):
    """Simulate network chunks instead of an already-read response body."""

    def __init__(self, chunks):
        self._chunks = chunks

    async def __aiter__(self):
        for chunk in self._chunks:
            yield chunk


class ApplicationTests(unittest.IsolatedAsyncioTestCase):
    @asynccontextmanager
    async def client_for(self, handler, settings=None):
        app = create_app(
            settings=settings or settings_for_test(),
            transport=httpx.MockTransport(handler),
        )
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://proxy.test",
            ) as client:
                yield client

    async def test_deepseek_request_uses_its_url_key_model_and_payload(self):
        requests = []

        def handler(request):
            requests.append(request)
            return httpx.Response(200, json={"id": "deepseek-response", "choices": []})

        async with self.client_for(handler) as client:
            response = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": "Bearer client-key-must-not-escape"},
                json={
                    "model": "deepseek/deepseek-v4-pro",
                    "top_p": 0.6,
                    "messages": [{"role": "user", "content": "hola"}],
                },
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(len(requests), 1)
        self.assertEqual(str(requests[0].url), "https://deepseek.test/v1/chat/completions")
        self.assertEqual(requests[0].headers["Authorization"], f"Bearer {DEEPSEEK_SECRET}")
        payload = json.loads(requests[0].content)
        self.assertEqual(payload["model"], "deepseek-v4-pro")
        self.assertEqual(payload["top_p"], 0.6)
        self.assertNotIn("reasoning_effort", payload)

    async def test_google_request_translates_reasoning_and_streams_unchanged(self):
        requests = []
        chunks = [
            b'data: {"choices":[{"delta":{"content":"hola"}}]}\n\n',
            b"data: [DONE]\n\n",
        ]

        def handler(request):
            requests.append(request)
            return httpx.Response(
                200,
                headers={"Content-Type": "text/event-stream"},
                stream=FragmentedStream(chunks),
            )

        async with self.client_for(handler) as client:
            response = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "google/gemini-custom",
                    "stream": True,
                    "reasoning_effort": "medium",
                    "messages": [{"role": "user", "content": "hola"}],
                },
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.content, b"".join(chunks))
        self.assertEqual(requests[0].headers["Authorization"], f"Bearer {GOOGLE_SECRET}")
        payload = json.loads(requests[0].content)
        self.assertEqual(payload["model"], "gemini-custom")
        self.assertNotIn("reasoning_effort", payload)
        self.assertEqual(
            payload["extra_body"]["google"]["thinking_config"]["thinking_level"],
            "medium",
        )
        self.assertTrue(payload["stream_options"]["include_usage"])

    async def test_transient_statuses_retry_same_provider_without_failover(self):
        cases = (
            # Prefijo explicito: un nombre sin proveedor ya no se fuerza a NVIDIA,
            # se resuelve como `auto` (ver test_phase9_provider_order.py).
            ("nvidia", "nvidia/moonshotai/kimi-k3.1-pro", "nvidia.test", 503),
            ("deepseek", "deepseek/deepseek-flash", "deepseek.test", 429),
            ("google", "google/gemini-test-model", "google.test", 503),
        )
        for provider, model, expected_host, status in cases:
            with self.subTest(provider=provider, status=status):
                requests = []

                def handler(request):
                    requests.append(request)
                    if len(requests) == 1:
                        return httpx.Response(
                            status,
                            headers={"Retry-After": "0"},
                            json={"error": {"message": "temporarily unavailable"}},
                        )
                    return httpx.Response(200, json={"id": "recovered", "choices": []})

                with patch("ai_router.http.asyncio.sleep", new=AsyncMock()) as sleep:
                    async with self.client_for(handler, settings_for_test(max_retries=2)) as client:
                        response = await client.post(
                            "/v1/chat/completions",
                            json={"model": model, "messages": []},
                        )

                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.json()["id"], "recovered")
                self.assertEqual(len(requests), 2)
                self.assertTrue(all(request.url.host == expected_host for request in requests))
                self.assertEqual(sleep.await_count, 1)

    async def test_final_503_preserves_bounded_retry_after(self):
        calls = 0

        def handler(_request):
            nonlocal calls
            calls += 1
            return httpx.Response(
                503,
                headers={"Retry-After": "4.8"},
                json={"error": {"message": "temporarily overloaded"}},
            )

        async with self.client_for(handler) as client:
            response = await client.post(
                "/v1/chat/completions",
                json={"model": "deepseek/deepseek-flash", "messages": []},
            )

        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.headers["Retry-After"], "4")
        self.assertEqual(response.json()["error"]["message"], "temporarily overloaded")
        self.assertEqual(calls, 1)

    async def test_unconfigured_or_unsupported_selection_never_calls_upstream(self):
        calls = 0

        def handler(_request):
            nonlocal calls
            calls += 1
            return httpx.Response(200, json={})

        settings = replace(settings_for_test(), deepseek=replace(settings_for_test().deepseek, api_key=""))
        async with self.client_for(handler, settings) as client:
            missing = await client.post(
                "/v1/chat/completions",
                json={"model": "deepseek/deepseek-flash", "messages": []},
            )
            auto = await client.post(
                "/v1/chat/completions", json={"model": "auto", "messages": []}
            )

        self.assertEqual(missing.status_code, 500)
        self.assertEqual(missing.json()["error"]["type"], "configuration_error")
        self.assertEqual(auto.status_code, 200)
        self.assertEqual(calls, 1)

    async def test_health_reports_each_provider_without_exposing_keys(self):
        def handler(_request):
            raise AssertionError("health must not call upstream")

        async with self.client_for(handler) as client:
            response = await client.get("/health")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json()["providers"],
            {"nvidia": True, "deepseek": True, "google": True},
        )
        for secret in (NVIDIA_SECRET, DEEPSEEK_SECRET, GOOGLE_SECRET):
            self.assertNotIn(secret, response.text)


if __name__ == "__main__":
    unittest.main()
