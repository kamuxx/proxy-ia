"""Offline contract tests for Phase 1: foundations with NVIDIA parity.

Run from the project root:
    .venv\\Scripts\\python.exe -m unittest discover -s test -p test_phase1_router.py -v

Every upstream response uses httpx.MockTransport. No API key or network is used.
"""

import json
import tempfile
import unittest
from contextlib import asynccontextmanager
from dataclasses import replace
from pathlib import Path
from unittest.mock import AsyncMock, patch

import httpx

from ai_router.config import load_dotenv, load_settings
from ai_router.providers.base import ProviderConfigurationError, UnknownProviderError
from ai_router.providers.nvidia import NvidiaAdapter
from ai_router.providers.registry import build_provider_registry
from ai_router.reasoning import ReasoningCache
from ai_router.app import create_app

TEST_SECRET = "unit-test-secret-not-a-real-key"
TEST_URL = "https://nvidia.test/v1/chat/completions"


def settings_for_test(**config_overrides):
    settings = load_settings(
        {
            "NVIDIA_API_KEY": TEST_SECRET,
            "NVIDIA_URL": TEST_URL,
            "NVIDIA_MODEL": "moonshotai/kimi-k3.1-pro",
        }
    )
    provider = replace(
        settings.nvidia,
        **{"min_request_interval": 0.0, "max_retries": 1, **config_overrides},
    )
    return replace(settings, nvidia=provider)


class ConfigurationTests(unittest.TestCase):
    def test_loads_provider_settings_without_exposing_the_api_key_in_repr(self):
        settings = settings_for_test()

        self.assertEqual(settings.nvidia.name, "nvidia")
        self.assertEqual(settings.nvidia.url, TEST_URL)
        self.assertEqual(settings.nvidia.model, "moonshotai/kimi-k3.1-pro")
        self.assertEqual(settings.nvidia.api_key, TEST_SECRET)
        self.assertTrue(settings.nvidia.is_configured)
        self.assertNotIn(TEST_SECRET, repr(settings))
        self.assertNotIn(TEST_SECRET, repr(settings.nvidia))

    def test_rejects_invalid_proxy_port_with_a_clear_error(self):
        with self.assertRaisesRegex(ValueError, "PROXY_PORT"):
            load_settings({"NVIDIA_API_KEY": TEST_SECRET, "PROXY_PORT": "not-a-port"})

    def test_dotenv_parser_preserves_existing_values_and_ignores_comments(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / ".env"
            path.write_text(
                "# comment\nexport NVIDIA_MODEL='model-from-file'\n"
                'PROXY_PORT="4100"\nINVALID_LINE\n',
                encoding="utf-8",
            )
            environ = {"NVIDIA_MODEL": "model-from-environment"}

            load_dotenv(path, environ)

        self.assertEqual(environ["NVIDIA_MODEL"], "model-from-environment")
        self.assertEqual(environ["PROXY_PORT"], "4100")
        self.assertNotIn("INVALID_LINE", environ)


class ProviderContractTests(unittest.TestCase):
    def test_nvidia_adapter_sanitizes_a_deep_copy_and_preserves_the_input(self):
        cache = ReasoningCache()
        adapter = NvidiaAdapter(settings_for_test().nvidia, reasoning_cache=cache)
        original = {
            "model": "moonshotai/kimi-k3.1-pro",
            "top_p": 1,
            "thinking": {"type": "enabled"},
            "messages": [
                {
                    "role": "assistant",
                    "content": "respuesta",
                    "reasoning": "pensamiento",
                    "thinking": "alias duplicado",
                }
            ],
        }

        prepared = adapter.prepare_payload(original)

        self.assertNotIn("top_p", prepared)
        self.assertNotIn("thinking", prepared)
        self.assertEqual(prepared["reasoning_effort"], "low")
        self.assertEqual(prepared["messages"][0]["reasoning_content"], "pensamiento")
        self.assertNotIn("reasoning", prepared["messages"][0])
        self.assertEqual(original["top_p"], 1)
        self.assertEqual(original["messages"][0]["reasoning"], "pensamiento")
        self.assertEqual(original["messages"][0]["thinking"], "alias duplicado")

    def test_openai_headers_replace_client_authorization_and_select_accept(self):
        adapter = NvidiaAdapter(settings_for_test().nvidia, reasoning_cache=ReasoningCache())

        stream_headers = adapter.build_headers(stream=True)
        json_headers = adapter.build_headers(stream=False)

        self.assertEqual(stream_headers["Authorization"], f"Bearer {TEST_SECRET}")
        self.assertEqual(stream_headers["Accept"], "text/event-stream")
        self.assertEqual(json_headers["Accept"], "application/json")
        self.assertEqual(json_headers["Content-Type"], "application/json")

    def test_registry_resolves_enabled_provider_and_rejects_unknown_names(self):
        registry = build_provider_registry(settings_for_test())

        self.assertIsInstance(registry.get("nvidia"), NvidiaAdapter)
        self.assertEqual(registry.enabled_names(), ("nvidia",))
        with self.assertRaises(UnknownProviderError):
            registry.get("does-not-exist")

    def test_registry_rejects_provider_with_an_empty_key(self):
        settings = load_settings({"NVIDIA_API_KEY": ""})
        registry = build_provider_registry(settings)

        self.assertEqual(registry.enabled_names(), ())
        with self.assertRaises(ProviderConfigurationError):
            registry.get("nvidia")


class FragmentedStream(httpx.AsyncByteStream):
    def __init__(self, chunks):
        self._chunks = chunks

    async def __aiter__(self):
        for chunk in self._chunks:
            yield chunk


class ApplicationTests(unittest.IsolatedAsyncioTestCase):
    @asynccontextmanager
    async def client_for(self, handler, settings=None):
        settings = settings or settings_for_test()
        cache = ReasoningCache()
        app = create_app(
            settings=settings,
            transport=httpx.MockTransport(handler),
            reasoning_cache=cache,
        )
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://proxy.test",
            ) as client:
                yield client, cache

    async def test_non_stream_request_is_adapted_and_response_reasoning_is_reused(self):
        upstream_payloads = []
        upstream_authorizations = []
        completion = {
            "id": "completion-1",
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "reasoning_content": "debo llamar a ping",
                        "tool_calls": [
                            {
                                "id": "call_phase1_cache",
                                "type": "function",
                                "function": {"name": "ping", "arguments": "{}"},
                            }
                        ],
                    }
                }
            ],
        }

        def handler(request):
            upstream_payloads.append(json.loads(request.content))
            upstream_authorizations.append(request.headers.get("Authorization"))
            if len(upstream_payloads) == 1:
                return httpx.Response(200, json=completion)
            return httpx.Response(200, json={"id": "completion-2", "choices": []})

        async with self.client_for(handler) as (client, _cache):
            first = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": "Bearer invalid-client-key"},
                json={
                    "model": "moonshotai/kimi-k3.1-pro",
                    "top_p": 1,
                    "messages": [{"role": "user", "content": "usa ping"}],
                },
            )
            second = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "moonshotai/kimi-k3.1-pro",
                    "messages": [
                        {"role": "user", "content": "usa ping"},
                        completion["choices"][0]["message"] | {"reasoning_content": None},
                        {"role": "tool", "tool_call_id": "call_phase1_cache", "content": "pong"},
                    ],
                },
            )

        self.assertEqual(first.status_code, 200)
        self.assertEqual(first.json(), completion)
        self.assertEqual(second.status_code, 200)
        self.assertEqual(upstream_authorizations, [f"Bearer {TEST_SECRET}"] * 2)
        self.assertNotIn("top_p", upstream_payloads[0])
        self.assertEqual(upstream_payloads[0]["reasoning_effort"], "low")
        assistant = upstream_payloads[1]["messages"][1]
        self.assertEqual(assistant["reasoning_content"], "debo llamar a ping")
        self.assertEqual(assistant["content"], "")

    async def test_fragmented_sse_is_transparent_and_captures_tool_reasoning(self):
        chunks = [
            b'data: {"choices":[{"delta":{"reasoning_content":"pens',
            b'ando","tool_calls":[{"index":0,"id":"call_fragmented",'
            b'"function":{"name":"pi',
            b'ng","arguments":"{}"}}]}}]}\r\n\r\n',
            b'data: {"choices":[{"delta":{"content":"listo"}}]}\n\n',
            b"data: [DONE]\n\n",
        ]

        def handler(_request):
            return httpx.Response(
                200,
                headers={"Content-Type": "text/event-stream"},
                stream=FragmentedStream(chunks),
            )

        async with self.client_for(handler) as (client, cache):
            response = await client.post(
                "/v1/chat/completions",
                json={"model": "moonshotai/kimi-k3.1-pro", "stream": True, "messages": []},
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.content, b"".join(chunks))
        self.assertTrue(response.headers["content-type"].startswith("text/event-stream"))
        self.assertEqual(response.headers["cache-control"], "no-cache")
        self.assertEqual(cache.get("tool:call_fragmented"), "pensando")

    async def test_retries_429_then_returns_the_successful_response(self):
        calls = 0

        def handler(_request):
            nonlocal calls
            calls += 1
            if calls == 1:
                return httpx.Response(429, json={"error": {"message": "slow down"}})
            return httpx.Response(200, json={"id": "after-retry", "choices": []})

        settings = settings_for_test(max_retries=2)
        with patch("ai_router.http.asyncio.sleep", new=AsyncMock()) as sleep:
            async with self.client_for(handler, settings) as (client, _cache):
                response = await client.post(
                    "/v1/chat/completions",
                    json={"model": "moonshotai/kimi-k3.1-pro", "messages": []},
                )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["id"], "after-retry")
        self.assertEqual(calls, 2)
        self.assertEqual(sleep.await_count, 1)

    async def test_maps_final_529_to_503_and_preserves_retry_after(self):
        def handler(_request):
            return httpx.Response(
                529,
                headers={"Retry-After": "12.5"},
                json={"error": {"message": "overloaded", "type": "upstream_error"}},
            )

        async with self.client_for(handler) as (client, _cache):
            response = await client.post(
                "/v1/chat/completions",
                json={"model": "moonshotai/kimi-k3.1-pro", "messages": []},
            )

        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.headers["retry-after"], "12")
        self.assertEqual(response.json()["error"]["message"], "overloaded")

    async def test_missing_key_returns_configuration_error_without_upstream_call(self):
        calls = 0

        def handler(_request):
            nonlocal calls
            calls += 1
            return httpx.Response(200, json={})

        settings = settings_for_test(api_key="")
        async with self.client_for(handler, settings) as (client, _cache):
            response = await client.post(
                "/v1/chat/completions",
                json={"model": "moonshotai/kimi-k3.1-pro", "messages": []},
            )

        self.assertEqual(response.status_code, 500)
        self.assertEqual(response.json()["error"]["type"], "configuration_error")
        self.assertEqual(calls, 0)

    async def test_invalid_json_returns_400_without_calling_upstream(self):
        calls = 0

        def handler(_request):
            nonlocal calls
            calls += 1
            return httpx.Response(200, json={})

        async with self.client_for(handler) as (client, _cache):
            response = await client.post(
                "/v1/chat/completions",
                content=b"{not-json",
                headers={"Content-Type": "application/json"},
            )

        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.json()["error"]["type"], "invalid_request_error")
        self.assertEqual(calls, 0)

    async def test_timeout_and_connection_errors_have_distinct_client_responses(self):
        async def check(exception, expected_status, expected_type):
            def handler(request):
                raise exception

            async with self.client_for(handler) as (client, _cache):
                response = await client.post(
                    "/v1/chat/completions",
                    json={"model": "moonshotai/kimi-k3.1-pro", "messages": []},
                )
            self.assertEqual(response.status_code, expected_status)
            self.assertEqual(response.json()["error"]["type"], expected_type)
            self.assertNotIn(TEST_SECRET, response.text)

        await check(httpx.ReadTimeout("slow upstream"), 504, "upstream_timeout")
        await check(httpx.ConnectError("connection refused"), 502, "upstream_connection_error")

    async def test_health_reports_status_without_exposing_the_key(self):
        def handler(_request):
            raise AssertionError("health must not call the provider")

        async with self.client_for(handler) as (client, _cache):
            response = await client.get("/health")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["status"], "ok")
        self.assertTrue(response.json()["api_key_configured"])
        self.assertEqual(response.json()["reasoning_cache_entries"], 0)
        self.assertNotIn(TEST_SECRET, response.text)


if __name__ == "__main__":
    unittest.main()
