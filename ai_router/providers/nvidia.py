"""NVIDIA-specific request and response behavior."""

import copy
from collections.abc import Callable
from typing import Any

from .. import reasoning
from ..reasoning import ReasoningCache
from ..types import ProviderConfig, UsageMetrics
from .openai_compatible import OpenAICompatibleAdapter


class NvidiaAdapter(OpenAICompatibleAdapter):
    def __init__(
        self, config: ProviderConfig, reasoning_cache: ReasoningCache | None = None
    ):
        super().__init__(config)
        self.reasoning_cache = (
            reasoning.REASONING_CACHE if reasoning_cache is None else reasoning_cache
        )

    def prepare_payload(self, payload: dict[str, Any]) -> dict[str, Any]:
        # Work on a copy: a later provider attempt must see the original request.
        body = super().prepare_payload(payload)
        return reasoning.sanitize_payload(body, self.reasoning_cache)

    def observe_json(self, completion: dict[str, Any]) -> None:
        reasoning.cache_from_completion(completion, self.reasoning_cache)

    def create_stream_capture(
        self,
        on_usage: Callable[[dict[str, Any]], UsageMetrics | None] | None = None,
    ) -> reasoning.StreamCapture:
        return reasoning.StreamCapture(self.reasoning_cache, on_usage=on_usage)
