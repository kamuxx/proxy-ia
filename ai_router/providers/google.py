"""Adapter for Google's OpenAI-compatible Gemini endpoint.

Google documents reasoning_effort as an alternative to its own thinking
configuration, but the two controls must not be sent together. Sending only the
native configuration makes the intended behavior explicit and preserves any
client-provided options such as include_thoughts.
"""

from ai_router.providers.openai_compatible import OpenAICompatibleAdapter


class GoogleAdapter(OpenAICompatibleAdapter):
    def prepare_payload(self, payload: dict) -> dict:
        prepared = super().prepare_payload(payload)
        effort = prepared.pop("reasoning_effort", None)

        google_options = prepared.setdefault("extra_body", {}).setdefault("google", {})
        thinking = google_options.setdefault("thinking_config", {})
        # An explicit native setting wins. A budget is also a thinking control,
        # so it must not be combined with a derived thinking_level.
        if effort is not None and not ({"thinking_level", "thinking_budget"} & thinking.keys()):
            thinking["thinking_level"] = effort

        if not thinking:
            del google_options["thinking_config"]
        if not google_options:
            del prepared["extra_body"]["google"]
        if not prepared["extra_body"]:
            del prepared["extra_body"]
        return prepared
