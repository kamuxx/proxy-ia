"""NVIDIA reasoning normalization and bounded in-memory compatibility cache."""

import json
from collections import OrderedDict
from collections.abc import Callable
from typing import Any

from .types import UsageMetrics

MAX_CACHE_ENTRIES = 200
REASONING_CACHE: "ReasoningCache"


class ReasoningCache:
    def __init__(self, maxlen: int = MAX_CACHE_ENTRIES):
        self.maxlen = maxlen
        self._store: OrderedDict[str, str] = OrderedDict()

    def put(self, key: str, value: str) -> None:
        if not key or not value:
            return
        self._store[key] = value
        self._store.move_to_end(key)
        while len(self._store) > self.maxlen:
            self._store.popitem(last=False)

    def get(self, key: str) -> str | None:
        value = self._store.get(key)
        if value is not None:
            self._store.move_to_end(key)
        return value

    def keys(self):
        return self._store.keys()

    def __len__(self) -> int:
        return len(self._store)


REASONING_CACHE = ReasoningCache()


def extract_message_reasoning(message: dict[str, Any]) -> str:
    for key in ("reasoning_content", "reasoning", "thinking"):
        value = message.get(key)
        if isinstance(value, str) and value:
            return value
    return ""


def normalize_messages(
    messages: list[dict[str, Any]], cache: ReasoningCache | None = None
) -> list[dict[str, Any]]:
    """Restore reasoning for tool turns and collapse provider-specific aliases."""
    cache = REASONING_CACHE if cache is None else cache
    normalized: list[dict[str, Any]] = []
    for message in messages:
        msg = dict(message)
        if msg.get("role") == "assistant":
            tool_calls = msg.get("tool_calls") or []
            reasoning = ""
            for key in ("reasoning_content", "reasoning", "thinking"):
                if msg.get(key):
                    reasoning = msg[key]
                    break
            if not reasoning and tool_calls:
                ids = [call.get("id") for call in tool_calls if isinstance(call, dict)]
                if len(ids) == 1 and ids[0]:
                    cached = cache.get(f"tool:{ids[0]}")
                    reasoning = cached if cached is not None else ""
            if reasoning:
                msg["reasoning_content"] = reasoning
            elif tool_calls:
                msg["reasoning_content"] = ""
            else:
                msg.pop("reasoning_content", None)
            for key in ("reasoning", "thinking", "reasoning_details"):
                msg.pop(key, None)
            if tool_calls and msg.get("content") is None:
                msg["content"] = ""
        else:
            for key in ("reasoning", "thinking", "reasoning_details"):
                msg.pop(key, None)
        normalized.append(msg)
    return normalized


def sanitize_payload(
    payload: dict[str, Any], cache: ReasoningCache | None = None
) -> dict[str, Any]:
    """Translate client reasoning options to NVIDIA's expected flat parameter."""
    body = dict(payload)
    for key in ("top_p", "thinking", "reasoning_details", "reasoning_content"):
        body.pop(key, None)
    reasoning = body.pop("reasoning", None)
    effort = body.get("reasoning_effort")
    if not effort and isinstance(reasoning, dict):
        effort = reasoning.get("effort")
    body["reasoning_effort"] = effort or "low"
    messages = body.get("messages")
    if isinstance(messages, list):
        body["messages"] = normalize_messages(messages, cache)
    return body


def cache_from_completion(
    completion: dict[str, Any], cache: ReasoningCache | None = None
) -> None:
    cache = REASONING_CACHE if cache is None else cache
    try:
        for choice in completion.get("choices", []):
            message = choice.get("message") or {}
            reasoning = extract_message_reasoning(message)
            if not reasoning:
                continue
            completion_id = completion.get("id")
            if completion_id:
                cache.put(f"completion:{completion_id}", reasoning)
            for call in message.get("tool_calls") or []:
                if isinstance(call, dict) and call.get("id"):
                    cache.put(f"tool:{call['id']}", reasoning)
    except (TypeError, AttributeError):
        return


class StreamCapture:
    """Observe SSE without changing a single byte sent to the client."""

    def __init__(
        self,
        cache: ReasoningCache | None = None,
        on_usage: Callable[[dict[str, Any]], UsageMetrics | None] | None = None,
    ):
        self._cache = REASONING_CACHE if cache is None else cache
        # The adapter knows each provider's usage names; the parser only reads SSE.
        self.on_usage = on_usage
        self._raw = b""
        self._decoders: dict[int, dict[str, json.JSONDecoder]] = {}
        self._reasoning: dict[int, str] = {}
        self._content: dict[int, str] = {}
        self._tool_calls: dict[int, dict[int, dict[str, Any]]] = {}
        self._events = 0
        self.usage: UsageMetrics | None = None

    def feed(self, data: bytes) -> None:
        self._raw += data
        while True:
            match = self._find_event_end(self._raw)
            if not match:
                return
            end, sep_len = match
            event_bytes = self._raw[:end]
            self._raw = self._raw[end + sep_len :]
            self._process_event(event_bytes.decode("utf-8", errors="replace"))

    @staticmethod
    def _find_event_end(data: bytes) -> tuple[int, int] | None:
        best = None
        for sep in (b"\r\n\r\n", b"\n\n", b"\r\r"):
            index = data.find(sep)
            if index != -1 and (best is None or index < best[0]):
                best = (index, len(sep))
        return best

    def _process_event(self, event_text: str) -> None:
        data_parts: list[str] = []
        for raw_line in event_text.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
            if raw_line.startswith("data:"):
                data_parts.append(raw_line[5:].lstrip())
        if not data_parts:
            return
        data = "\n".join(data_parts).strip()
        if not data or data == "[DONE]":
            return
        try:
            payload = json.loads(data)
        except json.JSONDecodeError:
            return
        self._events += 1
        # DeepSeek may attach usage to the last data chunk, before [DONE].
        if self.on_usage is not None and isinstance(payload.get("usage"), dict):
            self.usage = self.on_usage(payload)
        for choice in payload.get("choices", []):
            index = choice.get("index", 0)
            delta = choice.get("delta") or choice.get("message") or {}
            self._process_delta(index, delta)

    def _process_delta(self, index: int, delta: dict[str, Any]) -> None:
        for key in ("reasoning_content", "reasoning", "thinking"):
            value = delta.get(key)
            if isinstance(value, str) and value:
                self._reasoning[index] = self._reasoning.get(index, "") + value
                break
        content = delta.get("content")
        if isinstance(content, str) and content:
            self._content[index] = self._content.get(index, "") + content
        tool_calls = delta.get("tool_calls")
        if isinstance(tool_calls, list):
            self._merge_tool_calls(index, tool_calls)

    def _merge_tool_calls(self, index: int, tool_calls: list[Any]) -> None:
        if index not in self._decoders:
            self._decoders[index] = {}
            self._tool_calls[index] = {}
        decoders = self._decoders[index]
        store = self._tool_calls[index]
        for position, call in enumerate(tool_calls):
            if not isinstance(call, dict):
                continue
            call_index = call.get("index", position)
            entry = store.setdefault(call_index, {"id": "", "name": "", "arguments": ""})
            if call.get("id"):
                entry["id"] += str(call["id"])
            function = call.get("function")
            if not isinstance(function, dict):
                continue
            if function.get("name"):
                entry["name"] += str(function["name"])
            arguments = function.get("arguments")
            if isinstance(arguments, str) and arguments:
                entry["arguments"] += arguments
            complete = False
            if arguments:
                try:
                    json.loads(entry["arguments"])
                    complete = True
                except json.JSONDecodeError:
                    complete = False
            if not complete and arguments:
                for tail_len in range(len(arguments), 0, -1):
                    tail = arguments[-tail_len:]
                    if not tail or tail.isspace():
                        continue
                    if not (tail.startswith("{") or tail.startswith("[")):
                        continue
                    decoder = decoders.get(call_index)
                    if decoder is None:
                        decoder = json.JSONDecoder()
                        decoders[call_index] = decoder
                    buffer = entry["arguments"]
                    try:
                        _obj, end = decoder.raw_decode(buffer)
                        if buffer[end:].strip():
                            complete = True
                            break
                    except json.JSONDecodeError:
                        continue
            if complete:
                self._save_call_tool(index, entry)

    def _save_call_tool(self, index: int, entry: dict[str, str]) -> None:
        call_id = entry.get("id")
        if not call_id:
            return
        reasoning = self._reasoning.get(index, "")
        if reasoning:
            self._cache.put(f"tool:{call_id}", reasoning)

    def save(self) -> None:
        for index, reasoning in self._reasoning.items():
            if reasoning:
                self._cache.put(f"choice:{index}", reasoning)
        for index, calls in self._tool_calls.items():
            for call_index, entry in calls.items():
                if not entry.get("id"):
                    continue
                reasoning = self._reasoning.get(index, "")
                if reasoning:
                    self._cache.put(f"tool:{entry['id']}", reasoning)

    def summary(self) -> str:
        tool_names = []
        for calls in self._tool_calls.values():
            for entry in calls.values():
                if entry.get("name"):
                    tool_names.append(entry["name"])
        reasoning_chars = sum(len(value) for value in self._reasoning.values())
        content_chars = sum(len(value) for value in self._content.values())
        return (
            f"events={self._events} choices={len(self._reasoning) or len(self._content)} "
            f"reasoning={reasoning_chars} content={content_chars} "
            f"tools={len(tool_names)} [{', '.join(tool_names[:6])}]"
        )
