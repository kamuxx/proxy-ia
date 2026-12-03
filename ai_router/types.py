"""Small shared data structures used by the router."""

from dataclasses import dataclass, field


@dataclass(frozen=True, slots=True)
class ProviderConfig:
    """Configuration for one upstream provider.

    ``repr=False`` prevents an accidental log of this object from printing the key.
    """

    name: str
    api_key: str = field(default="", repr=False)
    url: str = ""
    model: str = ""
    connect_timeout: float = 20.0
    read_timeout: float = 600.0
    max_retries: int = 3
    min_request_interval: float = 2.6
    window_limit: int = 24
    window_seconds: float = 60.0
    retry_statuses: frozenset[int] = frozenset({429, 503, 529})
    api_key_header: str = "Authorization"
    api_key_prefix: str = "Bearer "

    @property
    def is_configured(self) -> bool:
        return bool(self.api_key.strip())


@dataclass(frozen=True, slots=True)
class AppSettings:
    """Typed settings for every provider, composed in one application."""

    nvidia: ProviderConfig
    deepseek: ProviderConfig = field(
        default_factory=lambda: ProviderConfig(
            name="deepseek",
            url="https://api.deepseek.com/chat/completions",
            model="deepseek-flash",
            retry_statuses=frozenset({429, 503}),
            min_request_interval=0.0,
        )
    )
    google: ProviderConfig = field(
        default_factory=lambda: ProviderConfig(
            name="google",
            url="https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
            model="gemini-3.8-flash",
            retry_statuses=frozenset({429, 503}),
            min_request_interval=0.0,
        )
    )
    # Ordered candidates for ``auto``. Explicit provider/model ignores this.
    router_providers: tuple[str, ...] = ("nvidia", "deepseek", "google")
    router_policy: str = "auto-cache"
    router_max_total_attempts: int = 3
    router_affinity_ttl_seconds: float = 1800.0
    router_affinity_entries: int = 1024
    host: str = "0.0.0.0"
    port: int = 4100
    reasoning_cache_entries: int = 200


@dataclass(frozen=True, slots=True)
class UsageMetrics:
    """Optional provider usage. Unknown values remain None, never fake zeros."""

    input_tokens: int | None = None
    output_tokens: int | None = None
    cached_tokens: int | None = None
    cache_hit_tokens: int | None = None
    cache_miss_tokens: int | None = None
