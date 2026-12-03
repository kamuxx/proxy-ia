"""FastAPI composition root and public OpenAI-compatible endpoints."""

import json
import logging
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
from .providers.registry import build_provider_registry, select_model
from .reasoning import ReasoningCache
from .types import AppSettings, Outcome

logger = logging.getLogger("local-ai-assistant")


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
) -> FastAPI:
    """Compose dependencies here so tests can replace network with a fake transport."""
    settings = settings or load_settings()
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
        version="0.6.0-phase6",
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
        try:
            fingerprint = conversation_fingerprint(payload)
            # Without a session header, the stable history hash is a best-effort key.
            # The fingerprint check still protects against accidental ID collisions.
            # Under ``balanced`` the hash cannot act as a key: the stable prefix of
            # a first turn is empty, so every new conversation would collide on the
            # same entry and the rotation would never advance. There, only the
            # explicit header identifies a session; no header means a new session.
            if settings.router_policy == "balanced":
                affinity_key = session_id
            else:
                affinity_key = session_id or f"fingerprint:{fingerprint}"
            # Resolved once per request: allows() may consume the single
            # half-open probe slot, so calling it again inside the retry loop
            # would silently starve the provider of its trial request.
            available: list[str] | None = None
            if requested_model == "auto":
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
                requested_model,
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

        candidates = [(provider_name, upstream_model)]
        if requested_model == "auto":
            candidates.extend(
                (name, getattr(settings, name).model)
                for name in available or ()
                if name != provider_name
            )
        client = getattr(request.app.state, "http_client", None)
        limiter = getattr(request.app.state, "rate_limiter", None)
        used_attempts = 0
        response = None
        for candidate_name, candidate_model in candidates:
            if requested_model == "auto" and not getattr(
                settings, candidate_name
            ).is_configured:
                continue
            remaining = settings.router_max_total_attempts - used_attempts
            if requested_model == "auto" and remaining < 1:
                break
            try:
                adapter = registry.get(candidate_name)
                # Every provider transforms its own deep copy of the client's history.
                prepared_payload = adapter.prepare_payload(payload)
                prepared_payload["model"] = candidate_model
            except (UnknownProviderError, ProviderConfigurationError) as exc:
                return error_response(500, str(exc), "configuration_error")

            # Reaching another candidate means one real provider failover.
            if requested_model == "auto" and used_attempts > 0:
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

            response = await send_upstream(
                adapter,
                prepared_payload,
                client=client,
                rate_limiter=limiter,
                attempt_budget=remaining if requested_model == "auto" else None,
                # send_upstream reports one final outcome, not each internal retry.
                on_complete=_record_outcome,
                on_usage=lambda usage, name=candidate_name: metrics.add_usage(
                    name, usage
                ),
            )
            if requested_model != "auto":
                return response
            used_attempts += min(adapter.config.max_retries, remaining)
            # A StreamingResponse is returned immediately: once it exists, no
            # later provider may replace it or append bytes after an interruption.
            if response.status_code not in {429, 503}:
                if response.status_code == 200:
                    request.app.state.route_affinity.remember(
                        affinity_key, fingerprint, candidate_name, candidate_model
                    )
                return response
            logger.warning(
                "[ROUTER] %s agotó sus intentos; se probará otro proveedor si queda presupuesto",
                candidate_name.upper(),
            )
        return response or error_response(
            503, "No configured provider is available", "configuration_error"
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
