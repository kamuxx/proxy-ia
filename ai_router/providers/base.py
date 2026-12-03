"""Provider-facing contracts and safe configuration errors."""

from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Any

from ..reasoning import StreamCapture
from ..types import ProviderConfig, UsageMetrics


class ProviderError(Exception):
    """Base exception for expected provider selection/configuration errors."""


class UnknownProviderError(ProviderError):
    pass


class ProviderConfigurationError(ProviderError):
    pass


class ProviderAdapter(ABC):
    """Strategy contract: adding a provider means implementing this small surface."""

    def __init__(self, config: ProviderConfig):
        self.config = config

    @abstractmethod
    def prepare_payload(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Return a provider-specific request without mutating the input."""

    @abstractmethod
    def build_headers(self, stream: bool) -> dict[str, str]:
        """Return only headers required by the upstream provider."""

    def create_stream_capture(
        self,
        on_usage: Callable[[dict[str, Any]], UsageMetrics | None] | None = None,
    ) -> StreamCapture:
        """Create a fresh observer for each stream; NVIDIA also saves reasoning."""
        return StreamCapture(on_usage=on_usage)

    def feed(self, chunk: bytes) -> None:
        """Accept raw streamed bytes without retaining them by default."""

    def save(self) -> None:
        """Finish the optional stream collection without side effects."""

    def observe_json(self, completion: dict[str, Any]) -> None:
        """Optional response hook; most providers do not need a local cache."""

    def observe_stream_chunk(self, chunk: dict[str, Any]) -> None:
        """Streaming counterpart of ``observe_json``; no-op by default."""

    def extract_usage(self, response: dict[str, Any]) -> UsageMetrics | None:
        """Read the common OpenAI usage shape without inventing missing values."""
        return self._usage_from_response(response)

    @staticmethod
    def _usage_from_response(
        response: dict[str, Any],
        cache_hit_key: str | None = None,
        cache_miss_key: str | None = None,
    ) -> UsageMetrics | None:
        usage = response.get("usage")
        if not isinstance(usage, dict):
            return None

        def optional_int(key: str) -> int | None:
            value = usage.get(key)
            return value if isinstance(value, int) and not isinstance(value, bool) else None

        details = usage.get("prompt_tokens_details")
        cached = details.get("cached_tokens") if isinstance(details, dict) else None
        if not isinstance(cached, int) or isinstance(cached, bool):
            cached = None
        cache_hit = optional_int(cache_hit_key) if cache_hit_key else None
        cache_miss = optional_int(cache_miss_key) if cache_miss_key else None
        return UsageMetrics(
            input_tokens=optional_int("prompt_tokens"),
            output_tokens=optional_int("completion_tokens"),
            # DeepSeek reports its cache hit as cached tokens too.
            cached_tokens=cached if cached is not None else cache_hit,
            cache_hit_tokens=cache_hit,
            cache_miss_tokens=cache_miss,
        )
