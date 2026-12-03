"""Small in-memory routing affinity cache.

This cache remembers an economical route, never a conversation. The complete
OpenAI ``messages`` array still travels in every upstream request.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence


def _canonical(value) -> str:
    """JSON with deterministic key order makes equivalent prefixes comparable."""
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def conversation_fingerprint(payload: dict, provider: str = "", model: str = "") -> str:
    """Hash stable request context, excluding only the latest user message.

    Tool order does not change this fingerprint. The returned hexadecimal
    digest can be logged safely; the original prompt and tools cannot be
    reconstructed from it.
    """
    messages = list(payload.get("messages") or [])
    if messages and messages[-1].get("role") == "user":
        messages.pop()
    tools = sorted(payload.get("tools") or [], key=_canonical)
    stable_prefix = {
        "provider": provider,
        "model": model or payload.get("model", ""),
        "messages": messages,
        "tools": tools,
        "reasoning_effort": payload.get("reasoning_effort"),
        "reasoning": payload.get("reasoning"),
        "extra_body": payload.get("extra_body"),
        "summary": payload.get("summary"),
    }
    return hashlib.sha256(_canonical(stable_prefix).encode("utf-8")).hexdigest()


class RouteAffinity:
    """Bounded LRU of successful automatic routes, guarded by a prefix hash.

    Reusing a session ID with different content is treated as a cache miss.
    That conservative behavior avoids sending a new conversation to a route
    merely because a client generated a colliding identifier.
    """

    def __init__(
        self,
        max_entries: int,
        ttl_seconds: float,
        clock: Callable[[], float] = time.monotonic,
    ):
        if max_entries < 1:
            raise ValueError("max_entries must be at least 1")
        if ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be greater than 0")
        self.max_entries = max_entries
        self.ttl_seconds = ttl_seconds
        self._clock = clock
        # session ID -> (prefix hash, provider, upstream model, last used).
        self._routes: OrderedDict[str, tuple[str, str, str, float]] = OrderedDict()

    def __len__(self) -> int:
        self._remove_expired()
        return len(self._routes)

    def get(self, session_id: str, fingerprint: str) -> tuple[str, str] | None:
        if not session_id:
            return None
        entry = self._routes.get(session_id)
        if entry is None:
            return None
        stored_fingerprint, provider, model, last_used = entry
        if self._clock() - last_used > self.ttl_seconds:
            del self._routes[session_id]
            return None
        if stored_fingerprint != fingerprint:
            return None
        self._routes.move_to_end(session_id)
        self._routes[session_id] = (stored_fingerprint, provider, model, self._clock())
        return provider, model

    def remember(
        self, session_id: str, fingerprint: str, provider: str, model: str
    ) -> None:
        if not session_id:
            return
        self._remove_expired()
        self._routes[session_id] = (fingerprint, provider, model, self._clock())
        self._routes.move_to_end(session_id)
        while len(self._routes) > self.max_entries:
            self._routes.popitem(last=False)

    def _remove_expired(self) -> None:
        now = self._clock()
        expired = [
            session_id
            for session_id, entry in self._routes.items()
            if now - entry[3] > self.ttl_seconds
        ]
        for session_id in expired:
            del self._routes[session_id]


class WeightedCycle:
    """Deterministic weighted rotation driven by the ``balanced`` policy.

    It spreads *new conversations* over the providers so no single API key pays
    for everything, but it never returns the same provider twice in a row: two
    consecutive sessions on the same key is exactly the spending this avoids.

    The cycle is a fixed list built once (for example weights 4/4/2 produce ten
    slots). ``next`` only moves a cursor, so the rotation survives a restart of
    a request and stays O(providers) per call.

    This object distributes sessions, never turns. Once a conversation has a
    route, :class:`RouteAffinity` keeps it there; moving a live conversation
    would break the provider-side prompt cache and cost more than it saves.
    """

    def __init__(self, weights: Mapping[str, int]) -> None:
        ordered = {name: int(weight) for name, weight in weights.items()}
        if not ordered or any(weight < 1 for weight in ordered.values()):
            raise ValueError(
                "WeightedCycle needs at least one provider with weight >= 1"
            )
        self._pattern = self._build(ordered)
        self._cursor = 0

    @staticmethod
    def _build(weights: dict[str, int]) -> list[str]:
        # Greedy: always take the provider with the most weight left that is not
        # the one just used. Ties keep the configured order, so the pattern is
        # reproducible for the same settings.
        positions = {name: index for index, name in enumerate(weights)}
        remaining = dict(weights)
        pattern: list[str] = []
        last = ""
        for _ in range(sum(remaining.values())):
            ready = [name for name, left in remaining.items() if left > 0]
            distinct = [name for name in ready if name != last] or ready
            chosen = max(distinct, key=lambda name: (remaining[name], -positions[name]))
            remaining[chosen] -= 1
            pattern.append(chosen)
            last = chosen
        return pattern

    def __len__(self) -> int:
        return len(self._pattern)

    def next(self, allowed: Sequence[str] | None = None) -> str | None:
        """Return the next provider in the cycle, skipping ones not ``allowed``.

        ``allowed`` is the set of providers the caller may use right now
        (configured and not parked by the circuit breaker). ``None`` means every
        provider in the cycle qualifies. Returns ``None`` when nothing in the
        cycle is allowed, and the cursor then stays put.
        """
        permitted = None if allowed is None else set(allowed)
        total = len(self._pattern)
        for offset in range(total):
            index = (self._cursor + offset) % total
            name = self._pattern[index]
            if permitted is None or name in permitted:
                self._cursor = (index + 1) % total
                return name
        return None
