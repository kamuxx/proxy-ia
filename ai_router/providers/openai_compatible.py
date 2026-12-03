"""Shared adapter for APIs accepting OpenAI chat-completion requests."""

import copy
from typing import Any

from .base import ProviderAdapter


class OpenAICompatibleAdapter(ProviderAdapter):
    """Safe common behavior; provider subclasses override only real differences."""

    def prepare_payload(self, payload: dict[str, Any]) -> dict[str, Any]:
        return copy.deepcopy(payload)

    def build_headers(self, stream: bool) -> dict[str, str]:
        if not self.config.is_configured:
            from .base import ProviderConfigurationError

            raise ProviderConfigurationError(
                f"{self.config.name}: API key is not configured"
            )
        return {
            self.config.api_key_header: (
                f"{self.config.api_key_prefix}{self.config.api_key}"
            ),
            "Content-Type": "application/json",
            "Accept": "text/event-stream" if stream else "application/json",
        }
