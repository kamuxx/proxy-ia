"""Explicit provider registration: this is the extension point for new adapters."""

from collections.abc import Callable, Sequence

from ..affinity import RouteAffinity, WeightedCycle
from ..reasoning import ReasoningCache
from ..types import AppSettings, ProviderConfig
from .base import ProviderAdapter, ProviderConfigurationError, UnknownProviderError
from .deepseek import DeepSeekAdapter
from .google import GoogleAdapter
from .nvidia import NvidiaAdapter

DIRECT_PROVIDERS = frozenset({"nvidia", "deepseek", "google"})


def select_model(
    model: str,
    settings: AppSettings,
    affinity: RouteAffinity | None = None,
    session_id: str = "",
    fingerprint: str = "",
    available: Sequence[str] | None = None,
    cycle: WeightedCycle | None = None,
) -> tuple[str, str]:
    """Resolve an explicit route or the economical route chosen by ``auto``.

    ``available`` is the ordered list of providers the circuit breaker is
    willing to use right now. It is computed once per request by the caller so
    that a half-open probe slot is claimed at most once. When it is ``None`` the
    historical behaviour (every configured provider) is preserved.

    ``cycle`` is the weighted rotation used by the ``balanced`` policy. It is
    only consulted for sessions with no remembered route, which is what spreads
    cost across providers without breaking the cacheable prefix of a live
    conversation.
    """
    if model != "auto":
        return select_direct_model(model, settings)
    if affinity is not None:
        remembered = affinity.get(session_id, fingerprint)
        if remembered is not None:
            provider_name, upstream_model = remembered
            if getattr(settings, provider_name).is_configured and (
                available is None or provider_name in available
            ):
                return remembered
    if settings.router_policy == "balanced" and cycle is not None:
        # A new session gets the next slot of the weighted rotation. The cycle
        # already excludes keyless providers, and ``allowed`` re-checks the
        # breaker so a parked provider is skipped instead of failing the call.
        allowed = [
            name
            for name in settings.router_providers
            if (available is None or name in available)
            and getattr(settings, name).is_configured
        ]
        picked = cycle.next(allowed)
        if picked is not None:
            return picked, getattr(settings, picked).model
    for name in settings.router_providers:
        if available is not None and name not in available:
            continue
        if getattr(settings, name).is_configured:
            return name, getattr(settings, name).model
    raise ProviderConfigurationError(
        "Model auto requires at least one configured provider API key"
    )


def select_direct_model(model: str, settings: AppSettings) -> tuple[str, str]:
    """Resolve a model name that carries an explicit provider prefix.

    ``auto`` is resolved separately by ``select_model``. A bare name such as
    ``org/modelo`` is **not** accepted here: it does not name a provider, so
    forcing it to NVIDIA would override ``ROUTER_PROVIDERS`` without the client
    having asked for it. The caller routes those names like ``auto``.
    """
    if model == "auto":
        raise ValueError("El modelo auto debe resolverse con select_model.")
    prefix, separator, remainder = model.partition("/")
    if separator and prefix in DIRECT_PROVIDERS:
        if not remainder:
            raise ValueError("Después del proveedor debe indicarse un modelo.")
        return prefix, remainder
    raise ValueError(
        "El modelo debe llevar el prefijo de un proveedor "
        "(nvidia/, deepseek/ o google/), o ser 'auto'."
    )


ProviderFactory = Callable[[ProviderConfig, ReasoningCache], ProviderAdapter]


class ProviderRegistry:
    def __init__(
        self,
        configs: dict[str, ProviderConfig],
        factories: dict[str, ProviderFactory],
        reasoning_cache: ReasoningCache,
    ):
        self._configs = configs
        self._factories = factories
        self._reasoning_cache = reasoning_cache
        self._instances: dict[str, ProviderAdapter] = {}

    def get(self, name: str) -> ProviderAdapter:
        if name not in self._factories:
            raise UnknownProviderError(f"Unknown provider: {name}")
        if name not in self._instances:
            config = self._configs[name]
            if not config.is_configured:
                raise ProviderConfigurationError(f"{name}: API key is not configured")
            self._instances[name] = self._factories[name](config, self._reasoning_cache)
        return self._instances[name]

    def enabled_names(self) -> tuple[str, ...]:
        return tuple(
            name
            for name, config in self._configs.items()
            if name in self._factories and config.is_configured
        )


def build_provider_registry(
    settings: AppSettings, reasoning_cache: ReasoningCache | None = None
) -> ProviderRegistry:
    # To add a provider later: create its adapter and add one factory entry here.
    factories: dict[str, ProviderFactory] = {
        "nvidia": lambda config, cache: NvidiaAdapter(config, reasoning_cache=cache),
        # New providers need only their adapter, settings, and one entry here.
        "deepseek": lambda config, cache: DeepSeekAdapter(config),
        "google": lambda config, cache: GoogleAdapter(config),
    }
    return ProviderRegistry(
        configs={
            "nvidia": settings.nvidia,
            "deepseek": settings.deepseek,
            "google": settings.google,
        },
        factories=factories,
        reasoning_cache=(
            reasoning_cache
            if reasoning_cache is not None
            else ReasoningCache(settings.reasoning_cache_entries)
        ),
    )
