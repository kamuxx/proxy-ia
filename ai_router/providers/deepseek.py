"""DeepSeek adapter.

DeepSeek is OpenAI-compatible and supports the standard thinking fields.
In particular, tool-call turns may require their previous reasoning_content.
Therefore this adapter does not copy NVIDIA's sanitization rules.
"""

from typing import Any

from ai_router.providers.openai_compatible import OpenAICompatibleAdapter
from ai_router.types import UsageMetrics


class DeepSeekAdapter(OpenAICompatibleAdapter):
    """Keep the OpenAI-compatible payload unchanged, using a safe deep copy."""

    def extract_usage(self, response: dict[str, Any]) -> UsageMetrics | None:
        """Translate DeepSeek's cache-specific names to our shared metrics."""
        return self._usage_from_response(
            response,
            cache_hit_key="prompt_cache_hit_tokens",
            cache_miss_key="prompt_cache_miss_tokens",
        )
