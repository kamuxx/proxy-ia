"""Explicit provider registration: this is the extension point for new adapters."""

from collections.abc import Callable

from ..affinity import RouteAffinity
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
) -> tuple[str, str]:
    """Resolve an explicit route or the economical route chosen by ``auto``."""
    if model != "auto":
        return select_direct_model(model, settings)
    if affinity is not None:
        remembered = affinity.get(session_id, fingerprint)
        if remembered is not None:
            provider_name, upstream_model = remembered
            if getattr(settings, provider_name).is_configured:
                return remembered
    for name in settings.router_providers:
        if getattr(settings, name).is_configured:
            return name, getattr(settings, name).model
    raise ProviderConfigurationError(
        "Model auto requires at least one configured provider API key"
    )


def select_direct_model(model: str, settings: AppSettings) -> tuple[str, str]:
    """Resolve explicit prefixes while preserving legacy NVIDIA model names.

    ``auto`` is resolved separately by ``select_model``.
    """
    if model == "auto":
        raise ValueError("El modelo auto debe resolverse con select_model.")
    prefix, separator, remainder = model.partition("/")
    if separator and prefix in DIRECT_PROVIDERS:
        if not remainder:
            raise ValueError("Después del proveedor debe indicarse un modelo.")
        return prefix, remainder
    return "nvidia", model or settings.nvidia.model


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
