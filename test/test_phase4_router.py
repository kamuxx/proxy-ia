"""Fase 4: uso de tokens, streaming transparente y métricas operativas.

Todas las respuestas upstream son simuladas con httpx.MockTransport: estas
pruebas no consumen saldo ni necesitan claves reales.
"""

from __future__ import annotations

import json
import unittest
import httpx
from httpx import ASGITransport, AsyncClient, MockTransport

from ai_router.app import create_app
from ai_router.http import send_upstream
from ai_router.providers.deepseek import DeepSeekAdapter
from ai_router.providers.google import GoogleAdapter
from ai_router.providers.nvidia import NvidiaAdapter
from ai_router.reasoning import ReasoningCache, StreamCapture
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


class FragmentedStream(httpx.AsyncByteStream):
    """Entrega fragmentos exactos y permite comprobar que se cerró."""

    def __init__(self, fragments: list[bytes], error: Exception | None = None) -> None:
        self.fragments = fragments
        self.error = error
        self.closed = False

    async def __aiter__(self):
        for fragment in self.fragments:
            yield fragment
        if self.error is not None:
            raise self.error

    async def aclose(self) -> None:
        self.closed = True


class UsageNormalizationTests(unittest.TestCase):
    def test_openai_usage_preserves_unknown_cache_fields_as_none(self) -> None:
        for adapter in (
            NvidiaAdapter(provider_config("nvidia")),
            GoogleAdapter(provider_config("google")),
        ):
            with self.subTest(provider=adapter.config.name):
                usage = adapter.extract_usage(
                    {
                        "usage": {
                            "prompt_tokens": 20,
                            "completion_tokens": 5,
                            "prompt_tokens_details": {"cached_tokens": 7},
                        }
                    }
                )
                self.assertIsNotNone(usage)
                self.assertEqual(usage.input_tokens, 20)
                self.assertEqual(usage.output_tokens, 5)
                self.assertEqual(usage.cached_tokens, 7)
                self.assertIsNone(usage.cache_hit_tokens)
                self.assertIsNone(usage.cache_miss_tokens)

    def test_deepseek_usage_normalizes_cache_hit_and_miss(self) -> None:
        adapter = DeepSeekAdapter(provider_config("deepseek"))
        usage = adapter.extract_usage(
            {
                "usage": {
                    "prompt_tokens": 30,
                    "completion_tokens": 8,
                    "prompt_cache_hit_tokens": 18,
                    "prompt_cache_miss_tokens": 12,
                }
            }
        )
        self.assertIsNotNone(usage)
        self.assertEqual(usage.cached_tokens, 18)
        self.assertEqual(usage.cache_hit_tokens, 18)
        self.assertEqual(usage.cache_miss_tokens, 12)

    def test_absent_usage_does_not_invent_zero_values(self) -> None:
        adapter = DeepSeekAdapter(provider_config("deepseek"))
        self.assertIsNone(adapter.extract_usage({"choices": []}))
        usage = adapter.extract_usage({"usage": {"prompt_tokens": 11}})
        self.assertIsNotNone(usage)
        self.assertEqual(usage.input_tokens, 11)
        self.assertIsNone(usage.output_tokens)
        self.assertIsNone(usage.cached_tokens)
        self.assertIsNone(usage.cache_hit_tokens)
        self.assertIsNone(usage.cache_miss_tokens)


class StreamObservationTests(unittest.IsolatedAsyncioTestCase):
    async def test_fragmented_sse_preserves_reasoning_and_reads_final_usage(self) -> None:
        cache = ReasoningCache(4)
        capture = StreamCapture(
            cache,
            on_usage=DeepSeekAdapter(provider_config("deepseek")).extract_usage,
        )
        event_one = (
            b'data: {"choices":[{"delta":{"reasoning_content":"Pensar",'
            b'"content":"Hola"}}]}\r\n\r\n'
        )
        event_two = (
            b'data: {"choices":[],"usage":{"prompt_tokens":12,'
            b'"completion_tokens":3,"prompt_cache_hit_tokens":8,'
            b'"prompt_cache_miss_tokens":4}}\n\ndata: [DONE]\n\n'
        )
        original = event_one + event_two
        forwarded = bytearray()
        # Los cortes caen dentro del JSON y de los separadores, no en líneas completas.
        for size in (1, 7, 3, 19, 2, 31, 5, 11, 37, 4096):
            if not original:
                break
            fragment, original = original[:size], original[size:]
            forwarded.extend(fragment)
            capture.feed(fragment)
        if original:
            forwarded.extend(original)
            capture.feed(original)

        self.assertEqual(bytes(forwarded), event_one + event_two)
        self.assertIsNotNone(capture.usage)
        self.assertEqual(capture.usage.input_tokens, 12)
        self.assertEqual(capture.usage.cache_hit_tokens, 8)
        self.assertEqual(capture.usage.cache_miss_tokens, 4)
        capture.save()
        self.assertEqual(cache.get("choice:0"), "Pensar")

    async def test_interrupted_stream_forwards_prefix_closes_and_reports_failure(self) -> None:
        stream = FragmentedStream(
            [b'data: {"choices":[{"delta":{"content":"parcial"}}]}\n\n'],
            RuntimeError("upstream disconnected"),
        )
        transport = MockTransport(
            lambda request: httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                stream=stream,
                request=request,
            )
        )
        adapter = DeepSeekAdapter(provider_config("deepseek"))
        completed: list[str] = []
        response = await send_upstream(
            adapter,
            {"model": "deepseek-model", "stream": True, "messages": []},
            client=httpx.AsyncClient(transport=transport),
            on_complete=completed.append,
        )
        received = bytearray()
        async for chunk in response.body_iterator:
            received.extend(chunk)

        self.assertIn(b"parcial", received)
        self.assertTrue(stream.closed)
        # Type migration only (bool -> Outcome). The scenario is unchanged: this
        # is a genuine upstream failure, so the outcome is "failure".
        self.assertEqual(completed, ["failure"])


class RequestLoggingTests(unittest.IsolatedAsyncioTestCase):
    async def test_each_attempt_logs_the_selected_provider_and_model(self) -> None:
        adapter = NvidiaAdapter(provider_config("nvidia"))
        transport = MockTransport(
            lambda request: httpx.Response(
                200,
                json={"id": "ok", "choices": []},
                request=request,
            )
        )
        async with httpx.AsyncClient(transport=transport) as client:
            with self.assertLogs("local-ai-assistant", level="INFO") as logs:
                response = await send_upstream(
                    adapter,
                    {"model": "nvidia/test-model", "messages": [], "stream": False},
                    client=client,
                )

        self.assertEqual(response.status_code, 200)
        self.assertIn(
            f"[NVIDIA] modelo=nvidia/test-model intento=1/{adapter.config.max_retries} stream=False",
            "\n".join(logs.output),
        )


class OperationalMetricsTests(unittest.IsolatedAsyncioTestCase):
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

    async def test_metrics_start_empty_with_null_token_totals(self) -> None:
        client = await self.make_client(create_app(settings_for("deepseek")))
        response = await client.get("/metrics")
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["failovers"], 0)
        provider = body["providers"]["deepseek"]
        self.assertEqual(provider["attempts"], 0)
        self.assertEqual(provider["successes"], 0)
        self.assertEqual(provider["failures"], 0)
        self.assertEqual(provider["streams"], 0)
        self.assertEqual(provider["stream_errors"], 0)
        for field in (
            "input_tokens",
            "output_tokens",
            "cached_tokens",
            "cache_hit_tokens",
            "cache_miss_tokens",
        ):
            self.assertIsNone(provider["tokens"][field])

    async def test_json_response_aggregates_usage_without_sensitive_content(self) -> None:
        secret = "prompt-privado-y-clave-secreta"
        transport = MockTransport(
            lambda request: httpx.Response(
                200,
                json={
                    "id": "response-id",
                    "choices": [{"message": {"role": "assistant", "content": "ok"}}],
                    "usage": {
                        "prompt_tokens": 10,
                        "completion_tokens": 5,
                        "prompt_cache_hit_tokens": 6,
                        "prompt_cache_miss_tokens": 4,
                    },
                },
            )
        )
        client = await self.make_client(
            create_app(settings_for("deepseek"), transport=transport)
        )
        completion = await client.post(
            "/v1/chat/completions",
            json={"model": "deepseek/model", "messages": [{"role": "user", "content": secret}]},
        )
        metrics = await client.get("/metrics")

        self.assertEqual(completion.status_code, 200)
        provider = metrics.json()["providers"]["deepseek"]
        self.assertEqual(provider["attempts"], 1)
        self.assertEqual(provider["successes"], 1)
        self.assertEqual(provider["failures"], 0)
        self.assertEqual(provider["tokens"]["input_tokens"], 10)
        self.assertEqual(provider["tokens"]["cache_hit_tokens"], 6)
        self.assertNotIn(secret, metrics.text)
        self.assertNotIn("test-key", metrics.text)
        self.assertNotIn("messages", metrics.text)

    async def test_fragmented_stream_is_byte_identical_and_aggregates_final_usage(self) -> None:
        upstream = (
            b'data: {"choices":[{"delta":{"content":"Hola"}}]}\r\n\r\n'
            b'data: {"choices":[],"usage":{"prompt_tokens":12,'
            b'"completion_tokens":3,"prompt_cache_hit_tokens":8,'
            b'"prompt_cache_miss_tokens":4}}\n\n'
            b'data: [DONE]\n\n'
        )
        stream = FragmentedStream([upstream[:17], upstream[17:63], upstream[63:]])
        transport = MockTransport(
            lambda request: httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                stream=stream,
                request=request,
            )
        )
        client = await self.make_client(
            create_app(settings_for("deepseek"), transport=transport)
        )
        response = await client.post(
            "/v1/chat/completions",
            json={"model": "deepseek/model", "stream": True, "messages": []},
        )
        metrics = await client.get("/metrics")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.content, upstream)
        self.assertTrue(stream.closed)
        provider = metrics.json()["providers"]["deepseek"]
        self.assertEqual(provider["attempts"], 1)
        self.assertEqual(provider["successes"], 1)
        self.assertEqual(provider["streams"], 1)
        self.assertEqual(provider["stream_errors"], 0)
        self.assertEqual(provider["tokens"]["input_tokens"], 12)
        self.assertEqual(provider["tokens"]["cache_hit_tokens"], 8)
        self.assertEqual(provider["tokens"]["cache_miss_tokens"], 4)

    async def test_upstream_error_is_counted_without_exposing_error_body(self) -> None:
        transport = MockTransport(
            lambda request: httpx.Response(
                503,
                json={"message": "upstream prompt-privado-y-clave-secreta"},
            )
        )
        client = await self.make_client(
            create_app(settings_for("deepseek"), transport=transport)
        )
        response = await client.post(
            "/v1/chat/completions",
            json={"model": "deepseek/model", "messages": []},
        )
        metrics = await client.get("/metrics")

        self.assertEqual(response.status_code, 503)
        provider = metrics.json()["providers"]["deepseek"]
        self.assertEqual(provider["attempts"], 1)
        self.assertEqual(provider["successes"], 0)
        self.assertEqual(provider["failures"], 1)
        self.assertNotIn("prompt-privado", metrics.text)
        self.assertNotIn("test-key", metrics.text)

    async def test_failover_counts_each_provider_and_one_failover(self) -> None:
        def upstream(request: httpx.Request) -> httpx.Response:
            if request.url.host == "nvidia.test":
                return httpx.Response(503, json={"message": "overloaded"})
            return httpx.Response(
                200,
                json={"choices": [], "usage": {"prompt_tokens": 2, "completion_tokens": 1}},
            )

        client = await self.make_client(
            create_app(
                settings_for("nvidia", "deepseek"),
                transport=MockTransport(upstream),
            )
        )
        response = await client.post(
            "/v1/chat/completions",
            json={"model": "auto", "messages": [{"role": "user", "content": "hola"}]},
        )
        metrics = await client.get("/metrics")

        self.assertEqual(response.status_code, 200)
        body = metrics.json()
        self.assertEqual(body["failovers"], 1)
        self.assertEqual(body["providers"]["nvidia"]["failures"], 1)
        self.assertEqual(body["providers"]["deepseek"]["successes"], 1)


class LauncherEventLoopTests(unittest.TestCase):
    """El lanzador debe poder crear un event loop válido en Python 3.14+.

    Python 3.14 eliminó las clases ``*EventLoopPolicy``; el loop debe pasarse
    como ``loop_factory`` a ``asyncio.run``.
    """

    def test_loop_factory_returns_a_runnable_loop(self) -> None:
        import asyncio
        import sys

        import nvidia_proxy

        factory = nvidia_proxy.loop_factory()

        if sys.platform == "win32":
            self.assertIs(factory, asyncio.SelectorEventLoop)

        async def probe() -> str:
            return "loop listo"

        if factory is None:
            self.assertEqual(asyncio.run(probe()), "loop listo")
        else:
            self.assertEqual(asyncio.run(probe(), loop_factory=factory), "loop listo")


if __name__ == "__main__":
    unittest.main()
