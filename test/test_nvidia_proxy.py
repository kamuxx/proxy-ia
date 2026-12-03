"""Regression tests for the local NVIDIA proxy.

Offline checks (no network):
    .venv\\Scripts\\python.exe test\\test_nvidia_proxy.py

Live smoke test against http://127.0.0.1:4000:
    .venv\\Scripts\\python.exe test\\test_nvidia_proxy.py --live
"""

import argparse
import asyncio
import json
import os
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nvidia_proxy import (  # noqa: E402
    MAX_CACHE_ENTRIES,
    REASONING_CACHE,
    RateLimiter,
    ReasoningCache,
    StreamCapture,
    retry_delay,
    sanitize_payload,
)

PROXY_URL = os.getenv("PROXY_URL", "http://127.0.0.1:4000/v1/chat/completions")
MODEL = os.getenv("NVIDIA_MODEL", "moonshotai/kimi-k3.1-pro")


def test_removes_top_p_root_thinking_and_sets_effort():
    payload = {
        "model": MODEL,
        "top_p": 1,
        "thinking": {"type": "enabled"},
        "messages": [{"role": "user", "content": "hola"}],
    }
    sanitize_payload(payload)
    assert "top_p" not in payload
    assert "thinking" not in payload
    assert payload["reasoning_effort"] == "low"


def test_root_reasoning_object_keeps_effort():
    payload = {
        "model": MODEL,
        "reasoning": {"effort": "medium"},
        "messages": [{"role": "user", "content": "hola"}],
    }
    sanitize_payload(payload)
    assert "reasoning" not in payload
    assert payload["reasoning_effort"] == "medium"


def test_collapses_duplicate_reasoning_aliases():
    payload = {
        "model": MODEL,
        "messages": [
            {"role": "user", "content": "hola"},
            {
                "role": "assistant",
                "content": "ok",
                "reasoning_content": "principal",
                "reasoning": "alias",
                "thinking": "alias",
                "reasoning_details": [{"type": "text", "text": "alias"}],
            },
        ],
    }
    sanitize_payload(payload)
    assistant = payload["messages"][1]
    assert assistant["reasoning_content"] == "principal"
    for alias in ("reasoning", "thinking", "reasoning_details"):
        assert alias not in assistant


def test_restores_reasoning_for_tool_calls_from_cache():
    call_id = "call_regression_cached"
    REASONING_CACHE.put(f"tool:{call_id}", "razonamiento del turno anterior")
    payload = {
        "model": MODEL,
        "messages": [
            {"role": "user", "content": "usa la herramienta"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": call_id,
                        "type": "function",
                        "function": {"name": "ping", "arguments": "{}"},
                    }
                ],
            },
        ],
    }
    sanitize_payload(payload)
    assistant = payload["messages"][1]
    assert assistant["reasoning_content"] == "razonamiento del turno anterior"
    assert assistant["content"] == ""


def test_tool_calls_without_reasoning_get_empty_string():
    payload = {
        "model": MODEL,
        "messages": [
            {"role": "user", "content": "usa la herramienta"},
            {
                "role": "assistant",
                "content": "llamando",
                "tool_calls": [
                    {
                        "id": "call_regression_missing",
                        "type": "function",
                        "function": {"name": "ping", "arguments": "{}"},
                    }
                ],
            },
        ],
    }
    sanitize_payload(payload)
    assert payload["messages"][1]["reasoning_content"] == ""


def test_stream_capture_caches_reasoning_by_tool_call_id():
    capture = StreamCapture()
    capture.feed_line('data: {"choices":[{"delta":{"reasoning_content":"pensando "}}]}')
    capture.feed_line(
        'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_stream_cached",'
        '"function":{"name":"ping","arguments":"{"}}]}}]}'
    )
    capture.feed_line('data: {"choices":[{"delta":{"reasoning_content":"aun"}}]}')
    capture.feed_line("data: [DONE]")
    capture.commit()
    assert REASONING_CACHE.get("tool:call_stream_cached") == "pensando aun"


def test_reasoning_cache_is_bounded():
    cache = ReasoningCache()
    for index in range(MAX_CACHE_ENTRIES + 50):
        cache.put(f"tool:bounded_{index}", "x")
    assert len(cache) <= MAX_CACHE_ENTRIES


class _FakeResponse:
    def __init__(self, headers: dict):
        self.headers = headers


def test_retry_delay_respects_retry_after_and_cap():
    assert 5.3 <= retry_delay(0, _FakeResponse({"retry-after": "5"})) <= 6.0
    assert 60.3 <= retry_delay(0, _FakeResponse({"retry-after": "9999"})) <= 61.0


def test_retry_delay_progressive_without_header():
    ranges = [(6.5, 8.0), (15.5, 17.0), (30.5, 32.0)]
    for attempt, (low, high) in enumerate(ranges):
        delay = retry_delay(attempt, None)
        assert low <= delay <= high, (attempt, delay)


def test_rate_limiter_enforces_min_interval():
    limiter = RateLimiter(min_interval=0.2, max_rpm=10, window=60.0)

    async def run() -> float:
        await limiter.acquire()
        started = time.monotonic()
        await limiter.acquire()
        return time.monotonic() - started

    assert asyncio.run(run()) >= 0.19


def test_rate_limiter_enforces_sliding_window():
    limiter = RateLimiter(min_interval=0.0, max_rpm=2, window=0.4)

    async def run() -> float:
        await limiter.acquire()
        await limiter.acquire()
        started = time.monotonic()
        await limiter.acquire()
        return time.monotonic() - started

    assert asyncio.run(run()) >= 0.35


def run_offline_tests() -> None:
    tests = [
        test_removes_top_p_root_thinking_and_sets_effort,
        test_root_reasoning_object_keeps_effort,
        test_collapses_duplicate_reasoning_aliases,
        test_restores_reasoning_for_tool_calls_from_cache,
        test_tool_calls_without_reasoning_get_empty_string,
        test_stream_capture_caches_reasoning_by_tool_call_id,
        test_reasoning_cache_is_bounded,
        test_retry_delay_respects_retry_after_and_cap,
        test_retry_delay_progressive_without_header,
        test_rate_limiter_enforces_min_interval,
        test_rate_limiter_enforces_sliding_window,
    ]
    for test in tests:
        test()
        print(f"ok - {test.__name__}")


def build_live_payload() -> dict:
    return {
        "model": MODEL,
        "stream": True,
        "top_p": 1,  # VS Code default, rejected by NVIDIA
        "thinking": {"type": "enabled"},
        "max_tokens": 256,
        "messages": [
            {"role": "user", "content": "Responde solo: ok"},
            {
                "role": "assistant",
                "content": "ok",
                "reasoning_content": "razonamiento previo",
                "reasoning": "alias duplicado",
                "thinking": "alias duplicado",
            },
            {"role": "user", "content": "Responde solo: listo"},
        ],
    }


def collect_stream(client: httpx.Client, headers: dict, payload: dict, label: str):
    events = 0
    content: list[str] = []
    with client.stream("POST", PROXY_URL, headers=headers, json=payload) as response:
        print(f"{label} status={response.status_code}")
        response.raise_for_status()
        for line in response.iter_lines():
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if not data or data == "[DONE]":
                continue
            try:
                event = json.loads(data)
            except json.JSONDecodeError:
                continue
            events += 1
            for choice in event.get("choices") or []:
                delta = choice.get("delta") or {}
                content.append(delta.get("content") or "")
    print(f"{label} eventos={events} texto={''.join(content)[:200]!r}")
    return events


def run_live_test() -> None:
    headers = {
        # The proxy must replace this with the real NVIDIA_API_KEY.
        "Authorization": "Bearer clave-invalida-de-vscode",
        "Accept": "text/event-stream",
    }
    with httpx.Client(timeout=180.0) as client:
        first_started = time.monotonic()
        first_events = collect_stream(client, headers, build_live_payload(), "peticion 1")
        second_started = time.monotonic()
        second_events = collect_stream(client, headers, build_live_payload(), "peticion 2")
    assert first_events > 0, "El proxy no devolvió eventos SSE en la primera petición"
    assert second_events > 0, "El proxy no devolvió eventos SSE en la segunda petición"
    gap = second_started - first_started
    print(f"separacion entre peticiones={gap:.2f}s")
    assert gap >= 2.5, f"El rate limiter no espació las peticiones ({gap:.2f}s)"


def main() -> None:
    parser = argparse.ArgumentParser(description="Regression tests for nvidia_proxy.py")
    parser.add_argument("--live", action="store_true", help="run the live smoke test on port 4000")
    args = parser.parse_args()

    run_offline_tests()
    if args.live:
        run_live_test()
        print("live smoke test ok")


if __name__ == "__main__":
    main()