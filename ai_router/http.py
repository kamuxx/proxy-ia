"""Async upstream HTTP transport, throttling, retries and SSE forwarding."""

import asyncio
import json
import logging
import random
import time
from collections import deque
from collections.abc import AsyncIterator, Callable
from typing import Any

import httpx
from fastapi.responses import JSONResponse, StreamingResponse

from .providers.base import ProviderAdapter
from .types import Outcome, UsageMetrics

logger = logging.getLogger("local-ai-assistant")

CONNECT_TIMEOUT = 20.0
READ_TIMEOUT = 600.0
MAX_RETRIES = 3
RETRY_STATUSES = {429, 529}
RETRY_AFTER_CAP = 60
RETRY_DELAYS = (6.0, 15.0, 30.0)
RETRY_JITTER_RATIO = 0.15
MIN_REQUEST_INTERVAL = 2.6
WINDOW_LIMIT = 24
WINDOW_SECONDS = 60.0


class RateLimiter:
    def __init__(
        self,
        min_interval: float = MIN_REQUEST_INTERVAL,
        window_limit: int = WINDOW_LIMIT,
        window_seconds: float = WINDOW_SECONDS,
    ):
        self.min_interval = min_interval
        self.window_limit = window_limit
        self.window_seconds = window_seconds
        self._last_request = 0.0
        self._window: deque[float] = deque()
        self._lock = asyncio.Lock()

    async def acquire(self) -> None:
        async with self._lock:
            now = time.monotonic()
            while self._window and self._window[0] < now - self.window_seconds:
                self._window.popleft()
            wait = 0.0
            if self._last_request:
                wait = max(wait, self._last_request + self.min_interval - now)
            if len(self._window) >= self.window_limit:
                wait = max(wait, self._window[0] + self.window_seconds - now)
            if wait > 0:
                logger.info("Rate limiter: waiting %.1fs", wait)
                await asyncio.sleep(wait)
                now = time.monotonic()
                while self._window and self._window[0] < now - self.window_seconds:
                    self._window.popleft()
            self._last_request = now
            self._window.append(now)


RATE_LIMITER = RateLimiter()


def error_response(
    status_code: int,
    message: str,
    error_type: str = "proxy_error",
    upstream_body: str | None = None,
    headers: dict[str, str] | None = None,
) -> JSONResponse:
    payload: dict[str, Any] = {
        "error": {"message": message, "type": error_type, "code": None}
    }
    if upstream_body:
        try:
            parsed = json.loads(upstream_body)
            if isinstance(parsed, dict):
                upstream_error = parsed.get("error", parsed)
                if isinstance(upstream_error, dict) and "type" in upstream_error:
                    payload["error"]["upstream_type"] = upstream_error["type"]
        except (json.JSONDecodeError, TypeError):
            pass
    return JSONResponse(status_code=status_code, content=payload, headers=headers)


def retry_delay(attempt: int, retry_after: str | None = None) -> float:
    if retry_after:
        try:
            value = float(retry_after)
            if value >= 0:
                return min(value, float(RETRY_AFTER_CAP))
        except (ValueError, TypeError):
            pass
    index = min(attempt, len(RETRY_DELAYS) - 1)
    base = RETRY_DELAYS[index]
    return base * (1.0 + random.uniform(0, RETRY_JITTER_RATIO))


def _stream_request_kwargs(payload: dict[str, Any]) -> dict[str, Any]:
    request = dict(payload)
    request["stream"] = True
    current = request.get("stream_options")
    options = dict(current) if isinstance(current, dict) else {}
    options["include_usage"] = True
    request["stream_options"] = options
    return request


async def send_upstream(
    adapter: ProviderAdapter,
    payload: dict[str, Any],
    client: httpx.AsyncClient | None = None,
    rate_limiter: RateLimiter | None = None,
    attempt_budget: int | None = None,
    on_complete: Callable[[Outcome], None] | None = None,
    on_usage: Callable[[UsageMetrics], None] | None = None,
) -> StreamingResponse | JSONResponse:
    owns_client = client is None
    config = adapter.config
    # Automatic routing shares this budget across providers. Explicit routes
    # leave it as None and retain the provider's original retry behavior.
    attempts = config.max_retries
    if attempt_budget is not None:
        if attempt_budget < 1:
            raise ValueError("attempt_budget must be at least 1")
        attempts = min(attempts, attempt_budget)
    request_timeout = httpx.Timeout(
        config.read_timeout,
        connect=config.connect_timeout,
        write=config.connect_timeout,
        pool=config.connect_timeout,
    )
    if owns_client:
        client = httpx.AsyncClient(timeout=request_timeout)
    assert client is not None
    streaming = bool(payload.get("stream"))

    def failure(*args: Any, **kwargs: Any) -> JSONResponse:
        if on_complete is not None:
            on_complete("failure")
        return error_response(*args, **kwargs)

    if rate_limiter is None:
        rate_limiter = RateLimiter(
            config.min_request_interval, config.window_limit, config.window_seconds
        )
    try:
        for attempt in range(attempts):
            try:
                # Show the actual routed model, including each retry/failover attempt.
                logger.info(
                    "[%s] modelo=%s intento=%d/%d stream=%s",
                    config.name.upper(),
                    payload.get("model"),
                    attempt + 1,
                    attempts,
                    streaming,
                )
                await rate_limiter.acquire()
                request_payload = _stream_request_kwargs(payload) if streaming else payload
                request = client.build_request(
                    "POST",
                    config.url,
                    json=request_payload,
                    headers=adapter.build_headers(streaming),
                    # Per-request so a shared client cannot leak one provider's
                    # timeouts into another. httpx measures ``read`` as the gap
                    # between reads, not wall-clock time.
                    timeout=request_timeout,
                )
                response = await client.send(request, stream=streaming)
                if response.status_code in config.retry_statuses:
                    if attempt < attempts - 1:
                        retry_after = response.headers.get("Retry-After")
                        delay = retry_delay(attempt, retry_after)
                        logger.warning(
                            "[%s %s] reintento %s/%s en %.1fs",
                            config.name.upper(),
                            response.status_code,
                            attempt + 1,
                            attempts - 1,
                            delay,
                        )
                        await response.aclose()
                        await asyncio.sleep(delay)
                        continue
                    if streaming:
                        await response.aread()
                    status = 503 if response.status_code == 529 else response.status_code
                    retry_after = response.headers.get("Retry-After")
                    retry_headers = {}
                    if retry_after:
                        try:
                            value = max(0, int(float(retry_after)))
                            retry_headers["Retry-After"] = str(min(value, RETRY_AFTER_CAP))
                        except (ValueError, TypeError):
                            retry_headers["Retry-After"] = str(RETRY_AFTER_CAP)
                    message = f"{config.name} transient error after {attempts} attempts"
                    try:
                        upstream = response.json().get("error", {})
                        if upstream.get("message"):
                            message = str(upstream["message"])
                    except (json.JSONDecodeError, AttributeError):
                        pass
                    return failure(
                        status,
                        message,
                        "rate_limit_exceeded",
                        response.text,
                        headers=retry_headers,
                    )
                if response.status_code >= 400:
                    if streaming:
                        await response.aread()
                    return failure(
                        response.status_code,
                        f"{config.name.upper()} upstream error: {response.status_code}",
                        "upstream_error",
                        response.text,
                    )
                if not streaming:
                    completion = response.json()
                    adapter.observe_json(completion)
                    usage = adapter.extract_usage(completion)
                    if usage is not None and on_usage is not None:
                        on_usage(usage)
                    if on_complete is not None:
                        on_complete("success")
                    return JSONResponse(content=completion)
                # Read the first byte before the client sees a 200. Once the
                # StreamingResponse exists the headers are already committed and
                # the router can no longer fail over to another provider.
                first_chunk: bytes
                iterator: AsyncIterator[bytes] | None = None
                if response.is_stream_consumed:
                    first_chunk = response.content
                else:
                    # ``aiter_raw`` yields the bytes exactly as they arrived on
                    # the wire, still gzip/deflate-encoded when the upstream
                    # negotiated compression. This router re-emits its own
                    # headers (no ``Content-Encoding``), so forwarding raw bytes
                    # hid the encoding from the client: it received binary gzip
                    # labelled as text/event-stream and could not parse a single
                    # choice. Decode here; the client must see plain SSE.
                    iterator = response.aiter_bytes()
                    try:
                        async with asyncio.timeout(config.first_byte_timeout):
                            first_chunk = await iterator.__anext__()
                    except TimeoutError:
                        await response.aclose()
                        return failure(
                            504,
                            f"{config.name.upper()} timeout waiting for first byte",
                            "upstream_timeout",
                        )
                    except StopAsyncIteration:
                        await response.aclose()
                        return failure(
                            502,
                            f"{config.name.upper()} returned an empty stream",
                            "upstream_error",
                        )
                return _make_streaming_response(
                    response,
                    adapter,
                    first_chunk=first_chunk,
                    iterator=iterator,
                    on_complete=on_complete,
                    on_usage=on_usage,
                )
            except asyncio.CancelledError:
                # Ctrl+C / server shutdown cancels this task mid-flight. Record
                # the outcome so the breaker does not count a client-side
                # cancellation as a provider failure, then let the cancellation
                # continue: swallowing it would keep the server from stopping.
                if on_complete is not None:
                    on_complete("cancelled")
                raise
            except httpx.TimeoutException as exc:
                # A timeout is not retried: waiting again on a silent provider
                # burns the failover budget without any chance of a different
                # answer. The router rotates instead (auto) or reports 504.
                return failure(504, f"{config.name.upper()} timeout: {exc}", "upstream_timeout")
            except httpx.ConnectError as exc:
                # Connection errors are cheap and often transient, so they keep
                # the retry the provider had before this phase.
                if attempt < attempts - 1:
                    delay = retry_delay(attempt)
                    await asyncio.sleep(delay)
                    continue
                return failure(
                    502, f"{config.name.upper()} connection error: {exc}", "upstream_connection_error"
                )
            except httpx.HTTPError as exc:
                return failure(502, f"{config.name.upper()} request error: {exc}", "upstream_error")
        return failure(502, f"{config.name.upper()} retries exhausted", "upstream_error")
    finally:
        if owns_client:
            await client.aclose()


async def _iter_chunks_with_gap_timeout(
    iterator: AsyncIterator[bytes], gap_seconds: float
) -> AsyncIterator[bytes]:
    """Yield chunks, failing with ``TimeoutError`` when the upstream goes silent.

    ``asyncio.timeout`` is deliberate: it raises ``TimeoutError``, which the
    stream handler records as a provider ``failure``. ``asyncio.wait_for`` would
    cancel with ``CancelledError`` instead, which is classified as ``cancelled``
    (the client left) and would never open the circuit breaker.
    """
    while True:
        try:
            async with asyncio.timeout(gap_seconds):
                chunk = await iterator.__anext__()
        except StopAsyncIteration:
            return
        yield chunk


def _make_streaming_response(
    response: httpx.Response,
    adapter: ProviderAdapter,
    first_chunk: bytes,
    iterator: AsyncIterator[bytes] | None = None,
    on_complete: Callable[[Outcome], None] | None = None,
    on_usage: Callable[[UsageMetrics], None] | None = None,
) -> StreamingResponse:
    def extract_usage(payload: dict[str, Any]) -> UsageMetrics | None:
        usage = adapter.extract_usage(payload)
        if usage is not None and on_usage is not None:
            on_usage(usage)
        return usage

    capture = adapter.create_stream_capture(on_usage=extract_usage)

    async def event_stream() -> AsyncIterator[bytes]:
        # Pessimistic default: any exit that is not the normal end of the
        # generator is a failure unless proven otherwise below.
        outcome: Outcome = "failure"
        try:
            # The first chunk was already read before the response was built.
            capture.feed(first_chunk)
            yield first_chunk
            if iterator is not None:
                async for chunk in _iter_chunks_with_gap_timeout(
                    iterator, adapter.config.stream_gap_timeout
                ):
                    capture.feed(chunk)
                    yield chunk
            outcome = "success"
        except (asyncio.CancelledError, GeneratorExit):
            # The consumer went away (client closed the connection, the ASGI
            # server cancelled us, or Starlette closed the iterator). This says
            # nothing about the provider, so it must NOT be recorded as failure:
            # the circuit breaker would otherwise open because of users simply
            # closing a tab.
            #
            # These two classes are caught explicitly because they derive from
            # BaseException: `except Exception` below does not see them.
            outcome = "cancelled"
            raise
        except Exception as exc:
            logger.error("Streaming error from %s: %s", adapter.config.name.upper(), exc)
            error_event = {
                "error": {
                    "message": f"Stream interrupted: {exc}",
                    "type": "stream_error",
                    "code": None,
                }
            }
            yield f"data: {json.dumps(error_event)}\n\ndata: [DONE]\n\n".encode()
        finally:
            # Report before the awaits: if we were cancelled, awaiting cleanup
            # can raise CancelledError again and would skip the callback,
            # losing the "cancelled" signal we just computed.
            if on_complete is not None:
                on_complete(outcome)
            try:
                await response.aclose()
            finally:
                capture.save()

    return StreamingResponse(
        event_stream(),
        status_code=response.status_code,
        headers={
            "Content-Type": "text/event-stream",
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )
