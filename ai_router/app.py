"""FastAPI composition root and public OpenAI-compatible endpoints."""

import json
import logging
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from .affinity import RouteAffinity, conversation_fingerprint
from .config import load_settings
from .http import RateLimiter, error_response, send_upstream
from .metrics import MetricsStore
from .providers.base import ProviderConfigurationError, UnknownProviderError
from .providers.registry import build_provider_registry, select_model
from .reasoning import ReasoningCache
from .types import AppSettings

logger = logging.getLogger("local-ai-assistant")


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
        version="0.5.0-phase5",
        lifespan=lifespan,
    )
    application.state.settings = settings
    application.state.provider_registry = registry
    application.state.metrics = metrics
    application.state.reasoning_cache = cache
    application.state.route_affinity = RouteAffinity(
        max_entries=settings.router_affinity_entries,
        ttl_seconds=settings.router_affinity_ttl_seconds,
    )

    @application.get("/metrics")
    async def operational_metrics():
        # Only aggregate counters are exposed; never prompts or provider secrets.
        return metrics.snapshot()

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
            affinity_key = session_id or f"fingerprint:{fingerprint}"
            provider_name, upstream_model = select_model(
                requested_model,
                settings,
                affinity=request.app.state.route_affinity,
                session_id=affinity_key,
                fingerprint=fingerprint,
            )
        except ProviderConfigurationError as exc:
            return error_response(500, str(exc), "configuration_error")
        except ValueError as exc:
            return error_response(400, str(exc), "invalid_request_error")

        candidates = [(provider_name, upstream_model)]
        if requested_model == "auto":
            candidates.extend(
                (name, getattr(settings, name).model)
                for name in settings.router_providers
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
            response = await send_upstream(
                adapter,
                prepared_payload,
                client=client,
                rate_limiter=limiter,
                attempt_budget=remaining if requested_model == "auto" else None,
                # send_upstream reports one final result, not each internal retry.
                on_complete=lambda success, name=candidate_name, stream=is_stream: (
                    metrics.finish(name, success, stream)
                ),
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
        }

    return application


app = create_app()
