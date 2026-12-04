"""FastAPI composition root and public OpenAI-compatible endpoints."""

import asyncio
import json
import logging
import time
from collections.abc import Callable
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from .affinity import RouteAffinity, WeightedCycle, conversation_fingerprint
from .breaker import CircuitBreaker
from .config import load_settings
from .http import RateLimiter, error_response, send_upstream
from .metrics import MetricsStore
from .providers.base import ProviderConfigurationError, UnknownProviderError
from .providers.registry import (
    DIRECT_PROVIDERS,
    build_provider_registry,
    select_model,
)
from .reasoning import ReasoningCache
from .types import AppSettings, Outcome

logger = logging.getLogger("local-ai-assistant")


class _ShutdownCancellationFilter(logging.Filter):
    """Hide uvicorn's traceback for tasks cancelled by Ctrl+C.

    A forced shutdown cancels every in-flight request and the lifespan loop.
    uvicorn reports that as ``Exception in ASGI application`` with the whole
    ``CancelledError`` stack, which reads like a crash even though it is the
    expected shutdown path. Only that cancellation is hidden: any other
    exception keeps its traceback.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        exc = record.exc_info[1] if record.exc_info else None
        return not isinstance(exc, asyncio.CancelledError)


def install_shutdown_cancellation_filter() -> None:
    """Silence shutdown noise on uvicorn's loggers. Idempotent by design."""
    for name in ("uvicorn.error", "uvicorn.access"):
        target = logging.getLogger(name)
        if not any(isinstance(item, _ShutdownCancellationFilter) for item in target.filters):
            target.addFilter(_ShutdownCancellationFilter())


def _annotate_router_response(
    response,
    provider: str,
    model: str,
    attempts: int,
    failover: bool,
):
    """Attach traceability headers to the response the client finally receives.

    Both ``JSONResponse`` and ``StreamingResponse`` expose a mutable
    ``headers`` mapping, so the same helper covers JSON and SSE.
    """
    response.headers["x-router-provider"] = provider
    response.headers["x-router-model"] = model
    response.headers["x-router-attempts"] = str(attempts)
    response.headers["x-router-failover"] = "true" if failover else "false"
    return response


def build_route_cycle(settings: AppSettings, enabled: tuple[str, ...]) -> WeightedCycle | None:
    """Return the weighted rotation for ``balanced``, or ``None`` otherwise.

    Keyless providers are dropped before the cycle is built: a provider that
    cannot answer must never consume a slot, or the router would look empty on
    the turns where it was that provider's turn.
    """
    if settings.router_policy != "balanced":
        return None
    weights = {name: weight for name, weight in settings.router_weights if name in enabled}
    if not weights:
        # No explicit weights: rotate evenly across the providers that can answer.
        weights = dict.fromkeys(enabled, 1)
    return WeightedCycle(weights) if weights else None


def create_app(
    settings: AppSettings | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
    reasoning_cache: ReasoningCache | None = None,
    clock: Callable[[], float] | None = None,
) -> FastAPI:
    """Compose dependencies here so tests can replace network with a fake transport."""
    settings = settings or load_settings()
    # Installed here so both the uvicorn runner and the tests inherit it.
    install_shutdown_cancellation_filter()
    # Injectable so the wall-clock deadline can be asserted without sleeping,
    # exactly like CircuitBreaker and RouteAffinity already do.
    monotonic = clock or time.monotonic
    cache = (
        reasoning_cache
        if reasoning_cache is not None
        else ReasoningCache(settings.reasoning_cache_entries)
    )
    registry = build_provider_registry(settings, cache)
    metrics = MetricsStore(registry.enabled_names())
    # One breaker for the whole app: all requests must see the same penalties.
    breaker = CircuitBreaker(
        failure_threshold=settings.router_breaker_failures,
        reset_seconds=settings.router_breaker_reset_seconds,
        # Seeded so /health reports every reachable provider from the first call.
        providers=registry.enabled_names(),
        # Trips are counted in the metrics store, not in the breaker.
        on_trip=metrics.breaker_trip,
    )

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        timeout = httpx.Timeout(
            settings.nvidia.read_timeout,
            connect=settings.nvidia.connect_timeout,
            write=settings.nvidia.connect_timeout,
            pool=settings.nvidia.connect_timeout,
        )
        client = httpx.AsyncClient(timeout=timeout, transport=transport)
        application.state.http_client = client
        # One limiter per application: requests must share the same time window.
        application.state.rate_limiter = RateLimiter(
            settings.nvidia.min_request_interval,
            settings.nvidia.window_limit,
            settings.nvidia.window_seconds,
        )
        try:
            yield
        finally:
            await client.aclose()

    application = FastAPI(
        title="Local AI Assistant Router",
        version="0.7.0-phase7",
        lifespan=lifespan,
    )
    application.state.settings = settings
    application.state.provider_registry = registry
    application.state.metrics = metrics
    application.state.reasoning_cache = cache
    application.state.circuit_breaker = breaker
    application.state.route_affinity = RouteAffinity(
        max_entries=settings.router_affinity_entries,
        ttl_seconds=settings.router_affinity_ttl_seconds,
    )
    # Built once: the cursor must survive across requests to actually rotate.
    application.state.route_cycle = build_route_cycle(settings, registry.enabled_names())

    @application.get("/metrics")
    async def operational_metrics():
        # Only aggregate counters are exposed; never prompts or provider secrets.
        # `breakers` mirrors the tri-state of each circuit (closed/open/half_open)
        # so a dashboard can tell a live trip from historical `breaker_trips`.
        return {**metrics.snapshot(), "breakers": breaker.snapshot()}

    @application.post("/v1/chat/completions")
    async def proxy_chat_completions(request: Request):
        try:
            payload = await request.json()
        except (json.JSONDecodeError, UnicodeDecodeError):
            return error_response(400, "Invalid JSON body", "invalid_request_error")
        if not isinstance(payload, dict):
            return error_response(
                400, "JSON body must be an object", "invalid_request_error"
            )

        requested_model = str(payload.get("model", ""))
        session_id = request.headers.get("X-Session-ID", "").strip()
        # A bare model name ("org/modelo") carries no provider prefix, so it is
        # not an explicit route: any client sending one would silently pin the
        # router to NVIDIA and make ROUTER_PROVIDERS decorative. Such names are
        # routed like `auto` and replaced by the configured model. An explicit
        # `proveedor/modelo` still forces its provider and never fails over.
        prefix, separator, _ = requested_model.partition("/")
        explicit_route = bool(separator) and prefix in DIRECT_PROVIDERS
        auto_mode = not explicit_route
        route_model = requested_model if explicit_route else "auto"
        try:
            fingerprint = conversation_fingerprint(payload)
            # Only the explicit header identifies a session. The stable-prefix
            # hash cannot stand in for it: on a first turn the prefix is empty,
            # so every new conversation hashes the same and inherits the route
            # of an unrelated chat; and it changes on every later turn, so it
            # would never hit twice. Without the header the configured order
            # decides; with it the route sticks for as long as it answers.
            affinity_key = session_id
            # Resolved once per request: allows() may consume the single
            # half-open probe slot, so calling it again inside the retry loop
            # would silently starve the provider of its trial request.
            available: list[str] | None = None
            if auto_mode:
                configured = [
                    name
                    for name in settings.router_providers
                    if getattr(settings, name).is_configured
                ]
                available = []
                for name in configured:
                    if breaker.allows(name):
                        available.append(name)
                    else:
                        # Counted even if fail-open later lets it through: the
                        # skip did happen, we just had no alternative.
                        metrics.breaker_skip()
                if not available:
                    # Fail-open: a breaker that parks every provider must not
                    # turn into an outage of the router itself.
                    available = configured
            provider_name, upstream_model = select_model(
                route_model,
                settings,
                affinity=request.app.state.route_affinity,
                session_id=affinity_key,
                fingerprint=fingerprint,
                available=available,
                cycle=request.app.state.route_cycle,
            )
        except ProviderConfigurationError as exc:
            return error_response(500, str(exc), "configuration_error")
        except ValueError as exc:
            return error_response(400, str(exc), "invalid_request_error")

        # The per-attempt log inside send_upstream shows the routed model, which
        # is not enough to answer "why this provider". Log the decision once.
        logger.info(
            "[ROUTER] pedido=%s -> proveedor=%s modelo=%s%s",
            requested_model or "(vacio)",
            provider_name,
            upstream_model,
            "" if explicit_route else " (sin prefijo, resuelto como auto)",
        )

        candidates = [(provider_name, upstream_model)]
        if auto_mode:
            ordered = [provider_name] + [
                name for name in (available or ()) if name != provider_name
            ]
            # ``available`` is already filtered by is_configured and the breaker
            # in this same request, so no candidate can be keyless.
            candidates = [(name, getattr(settings, name).model) for name in ordered]
        client = getattr(request.app.state, "http_client", None)
        limiter = getattr(request.app.state, "rate_limiter", None)
        used_attempts = 0
        attempts_made = 0
        response = None
        deadline = monotonic() + settings.router_request_deadline_seconds
        for candidate_name, candidate_model in candidates:
            if monotonic() >= deadline:
                # The request as a whole has run out of its wall-clock budget;
                # starting another provider would only make the client wait more.
                logger.warning(
                    "[ROUTER] deadline de %.0fs agotado; no se intenta %s",
                    settings.router_request_deadline_seconds,
                    candidate_name.upper(),
                )
                break
            remaining = settings.router_max_total_attempts - used_attempts
            if auto_mode and remaining < 1:
                break
            try:
                adapter = registry.get(candidate_name)
                # Every provider transforms its own deep copy of the client's history.
                prepared_payload = adapter.prepare_payload(payload)
                prepared_payload["model"] = candidate_model
            except (UnknownProviderError, ProviderConfigurationError) as exc:
                return error_response(500, str(exc), "configuration_error")

            # Reaching another candidate means one real provider failover.
            if auto_mode and used_attempts > 0:
                metrics.failover()
            is_stream = bool(payload.get("stream"))
            metrics.start(candidate_name, is_stream)

            def _record_outcome(
                outcome: Outcome,
                name: str = candidate_name,
                stream: bool = is_stream,
            ) -> None:
                # Called once per provider batch (final retries already folded in).
                # The store takes the three-state outcome directly: a client
                # disconnect lands in `cancelled`, not in `failures`.
                metrics.finish(name, outcome, stream)
                # The breaker records every real attempt, including explicit
                # routes, so a directly-called failing provider is still parked.
                breaker.record(name, outcome)

            # Reserve one attempt per candidate still waiting. With a budget of
            # 3 and 3 providers each one gets exactly one chance instead of the
            # first candidate spending the whole budget and starving failover.
            per_candidate: int | None = None
            if auto_mode:
                restantes = len(candidates) - attempts_made
                per_candidate = max(1, remaining - (restantes - 1))

            attempts_made += 1
            response = await send_upstream(
                adapter,
                prepared_payload,
                client=client,
                rate_limiter=limiter,
                attempt_budget=per_candidate,
                # send_upstream reports one final outcome, not each internal retry.
                on_complete=_record_outcome,
                on_usage=lambda usage, name=candidate_name: metrics.add_usage(
                    name, usage
                ),
            )
            if not auto_mode:
                return _annotate_router_response(
                    response, candidate_name, candidate_model, attempts_made, False
                )
            used_attempts += min(adapter.config.max_retries, per_candidate or 1)
            # A StreamingResponse is returned immediately: once it exists, no
            # later provider may replace it or append bytes after an interruption.
            # 504 joins the transient set: a silent provider is unavailable and
            # ``auto`` must rotate instead of ending the request.
            if response.status_code not in {429, 503, 504}:
                if response.status_code == 200:
                    request.app.state.route_affinity.remember(
                        affinity_key, fingerprint, candidate_name, candidate_model
                    )
                return _annotate_router_response(
                    response,
                    candidate_name,
                    candidate_model,
                    attempts_made,
                    attempts_made > 1,
                )
            logger.warning(
                "[ROUTER] %s agotó sus intentos; se probará otro proveedor si queda presupuesto",
                candidate_name.upper(),
            )
        if response is None:
            return error_response(
                503, "No configured provider is available", "configuration_error"
            )
        last_name, last_model = candidates[attempts_made - 1]
        return _annotate_router_response(
            response, last_name, last_model, attempts_made, attempts_made > 1
        )

    @application.get("/health")
    async def health():
        return {
            "status": "ok",
            "upstream": "nvidia",
            "model": settings.nvidia.model,
            "api_key_configured": settings.nvidia.is_configured,
            "providers": {
                name: getattr(settings, name).is_configured
                for name in ("nvidia", "deepseek", "google")
            },
            "reasoning_cache_entries": len(cache),
            # Public breaker state: tells an operator why the router is
            # currently avoiding a provider. `snapshot()` copies the values, so
            # callers cannot mutate live breaker state through the response.
            "breakers": breaker.snapshot(),
        }

    return application


app = create_app()
