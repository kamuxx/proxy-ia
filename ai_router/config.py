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
    if router_policy != "auto-cache":
        raise ValueError("ROUTER_POLICY currently supports only auto-cache")

    return AppSettings(
        nvidia=nvidia,
        deepseek=deepseek,
        google=google,
        router_providers=router_providers,
        router_policy=router_policy,
        router_max_total_attempts=_integer(env, "ROUTER_MAX_TOTAL_ATTEMPTS", 3, 1, 3),
        router_affinity_ttl_seconds=_positive_float(
            env, "ROUTER_AFFINITY_TTL_SECONDS", 1800.0
        ),
        router_affinity_entries=_integer(env, "ROUTER_AFFINITY_ENTRIES", 1024, 1, 100000),
        host=env.get("PROXY_HOST", "0.0.0.0"),
        port=_integer(env, "PROXY_PORT", 4100, 1, 65535),
        reasoning_cache_entries=_integer(env, "REASONING_CACHE_ENTRIES", 200, 1, 10000),
    )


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
