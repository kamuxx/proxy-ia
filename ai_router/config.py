"""Environment loading and validated application settings."""

import os
from collections.abc import Mapping, MutableMapping
from pathlib import Path

from .types import AppSettings, ProviderConfig

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENV_PATH = PROJECT_ROOT / ".env"


def load_dotenv(path: Path = ENV_PATH, environ: MutableMapping[str, str] | None = None) -> None:
    """Load simple KEY=VALUE lines without overwriting existing environment values.

    This intentionally supports the small dotenv subset this project needs; it is
    not a shell and never executes values from the file.
    """
    environ = os.environ if environ is None else environ
    if not path.is_file():
        return

    for raw_line in path.read_text(encoding="utf-8-sig").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].lstrip()
        key, separator, value = line.partition("=")
        if not separator or not key.strip():
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        environ.setdefault(key.strip(), value)


def _integer(env: Mapping[str, str], key: str, default: int, minimum: int, maximum: int) -> int:
    raw = env.get(key)
    try:
        value = int(raw) if raw is not None else default
    except ValueError as exc:
        raise ValueError(f"{key} must be an integer; got {raw!r}") from exc
    if not minimum <= value <= maximum:
        raise ValueError(f"{key} must be between {minimum} and {maximum}; got {value}")
    return value


def load_settings(env: Mapping[str, str] | None = None) -> AppSettings:
    """Build settings from the supplied mapping, or from .env plus os.environ."""
    if env is None:
        load_dotenv()
        env = os.environ

    nvidia = ProviderConfig(
        name="nvidia",
        api_key=env.get("NVIDIA_API_KEY", ""),
        url=env.get("NVIDIA_URL", "https://integrate.api.nvidia.com/v1/chat/completions"),
        model=env.get("NVIDIA_MODEL", "moonshotai/kimi-k3.1-pro"),
        min_request_interval=_float(env, "NVIDIA_MIN_REQUEST_INTERVAL", 2.6),
        max_retries=_integer(env, "NVIDIA_MAX_RETRIES", 3, 1, 3),
        connect_timeout=_positive_float(env, "NVIDIA_CONNECT_TIMEOUT", 20.0),
        read_timeout=_positive_float(env, "NVIDIA_READ_TIMEOUT", 300.0),
        first_byte_timeout=_positive_float(env, "NVIDIA_FIRST_BYTE_TIMEOUT", 60.0),
        stream_gap_timeout=_positive_float(env, "NVIDIA_STREAM_GAP_TIMEOUT", 60.0),
    )
    # DeepSeek and Google both document 429 and 503 as transient responses.
    # Empty keys are valid at startup: they only disable explicit selection.
    deepseek = ProviderConfig(
        name="deepseek",
        api_key=env.get("DEEPSEEK_API_KEY", ""),
        url=env.get("DEEPSEEK_URL", "https://api.deepseek.com/chat/completions"),
        # Official DeepSeek-V4.1-Flash model ID.
        # Source: https://api-docs.deepseek.com/quick_start/pricing/
        model=env.get("DEEPSEEK_MODEL", "deepseek-flash"),
        retry_statuses=frozenset({429, 503}),
        min_request_interval=_float(env, "DEEPSEEK_MIN_REQUEST_INTERVAL", 0.0),
        max_retries=_integer(env, "DEEPSEEK_MAX_RETRIES", 3, 1, 3),
        connect_timeout=_positive_float(env, "DEEPSEEK_CONNECT_TIMEOUT", 20.0),
        read_timeout=_positive_float(env, "DEEPSEEK_READ_TIMEOUT", 300.0),
        first_byte_timeout=_positive_float(env, "DEEPSEEK_FIRST_BYTE_TIMEOUT", 60.0),
        stream_gap_timeout=_positive_float(env, "DEEPSEEK_STREAM_GAP_TIMEOUT", 60.0),
    )
    google = ProviderConfig(
        name="google",
        api_key=env.get("GOOGLE_API_KEY", ""),
        url=env.get(
            "GOOGLE_URL",
            "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
        ),
        model=env.get("GOOGLE_MODEL", "gemini-3.8-flash"),
        retry_statuses=frozenset({429, 503}),
        min_request_interval=_float(env, "GOOGLE_MIN_REQUEST_INTERVAL", 0.0),
        max_retries=_integer(env, "GOOGLE_MAX_RETRIES", 3, 1, 3),
        connect_timeout=_positive_float(env, "GOOGLE_CONNECT_TIMEOUT", 20.0),
        read_timeout=_positive_float(env, "GOOGLE_READ_TIMEOUT", 300.0),
        first_byte_timeout=_positive_float(env, "GOOGLE_FIRST_BYTE_TIMEOUT", 60.0),
        stream_gap_timeout=_positive_float(env, "GOOGLE_STREAM_GAP_TIMEOUT", 60.0),
    )
    router_providers = tuple(
        name.strip().lower()
        for name in env.get("ROUTER_PROVIDERS", "nvidia,deepseek,google").split(",")
        if name.strip()
    )
    if (
        not router_providers
        or any(name not in {"nvidia", "deepseek", "google"} for name in router_providers)
        or len(set(router_providers)) != len(router_providers)
    ):
        raise ValueError(
            "ROUTER_PROVIDERS must be an ordered list of unique nvidia, deepseek, google"
        )
    router_policy = env.get("ROUTER_POLICY", "auto-cache").strip().lower()
    if router_policy not in {"auto-cache", "balanced"}:
        raise ValueError("ROUTER_POLICY supports only auto-cache or balanced")
    # Weights only matter for ``balanced``; parsing is unconditional so a typo
    # fails at start-up instead of silently rotating evenly.
    router_weights = _parse_weights(env.get("ROUTER_WEIGHTS", ""), router_providers)

    return AppSettings(
        nvidia=nvidia,
        deepseek=deepseek,
        google=google,
        router_providers=router_providers,
        router_policy=router_policy,
        router_weights=router_weights,
        router_max_total_attempts=_integer(env, "ROUTER_MAX_TOTAL_ATTEMPTS", 3, 1, 3),
        router_affinity_ttl_seconds=_positive_float(
            env, "ROUTER_AFFINITY_TTL_SECONDS", 1800.0
        ),
        router_affinity_entries=_integer(env, "ROUTER_AFFINITY_ENTRIES", 1024, 1, 100000),
        # Breaker defaults are conservative: three strikes and one minute parked.
        router_breaker_failures=_integer(env, "ROUTER_BREAKER_FAILURES", 3, 1, 20),
        router_breaker_reset_seconds=_positive_float(
            env, "ROUTER_BREAKER_RESET_SECONDS", 60.0
        ),
        # Hard wall-clock ceiling for a whole request, across all attempts.
        router_request_deadline_seconds=_positive_float(
            env, "ROUTER_REQUEST_DEADLINE_SECONDS", 900.0
        ),
        host=env.get("PROXY_HOST", "0.0.0.0"),
        port=_integer(env, "PROXY_PORT", 4100, 1, 65535),
        reasoning_cache_entries=_integer(env, "REASONING_CACHE_ENTRIES", 200, 1, 10000),
    )


def _parse_weights(raw: str, allowed: tuple[str, ...]) -> tuple[tuple[str, int], ...]:
    """Parse ``ROUTER_WEIGHTS`` such as ``nvidia=4,deepseek=4,google=2``.

    The order is preserved because it decides who wins a tie in
    :class:`~ai_router.affinity.WeightedCycle`. An empty value is valid and
    means "no explicit weights"; anything else must be ``name=positive_int``
    for a provider that is allowed by ``ROUTER_PROVIDERS``.
    """
    if not raw.strip():
        return ()

    weights: list[tuple[str, int]] = []
    for chunk in raw.split(","):
        name, separator, value = chunk.strip().partition("=")
        if not separator:
            raise ValueError(f"ROUTER_WEIGHTS entries must look like name=4; got {chunk!r}")
        name = name.strip().lower()
        if name not in allowed:
            raise ValueError(f"ROUTER_WEIGHTS names must be one of {', '.join(allowed)}; got {name!r}")
        try:
            weight = int(value.strip())
        except ValueError as exc:
            raise ValueError(f"ROUTER_WEIGHTS weight for {name} must be an integer; got {value!r}") from exc
        if weight < 1:
            raise ValueError(f"ROUTER_WEIGHTS weight for {name} must be >= 1; got {weight}")
        if any(name == existing for existing, _ in weights):
            raise ValueError(f"ROUTER_WEIGHTS repeats provider {name!r}")
        weights.append((name, weight))
    return tuple(weights)


def _positive_float(env: Mapping[str, str], key: str, default: float) -> float:
    value = _float(env, key, default)
    if value <= 0:
        raise ValueError(f"{key} must be greater than 0; got {value}")
    return value


def _float(env: Mapping[str, str], key: str, default: float) -> float:
    raw = env.get(key)
    try:
        value = float(raw) if raw is not None else default
    except ValueError as exc:
        raise ValueError(f"{key} must be a number; got {raw!r}") from exc
    if value < 0:
        raise ValueError(f"{key} must be zero or greater; got {value}")
    return value
