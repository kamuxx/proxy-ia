"""Per-provider circuit breaker.

Why this exists
---------------
When one provider starts failing (quota exhausted, 5xx storm, network down),
every request still tries it first. That wastes latency on every caller and
keeps hammering a provider that is already unhappy. The breaker remembers the
bad news and makes the router skip that provider for a while, then lets a single
"probe" request through to find out whether it recovered.

The three states
----------------
``closed``     Normal operation. Requests are allowed. Consecutive failures are
               counted; reaching ``failure_threshold`` opens the breaker.
``open``       Requests are refused until ``reset_seconds`` elapse. Time alone
               closes nothing: it only permits a probe.
``half_open``  Exactly one request is allowed through as a probe. Its outcome
               decides the next state: success -> ``closed``, failure -> ``open``
               (with a fresh cooldown).

Why a cancellation is not a failure
-----------------------------------
If the user closes the browser tab, the stream is cancelled. The provider did
nothing wrong, so counting that as a failure would open the breaker because of
our own clients. ``"cancelled"`` therefore changes no health counter; its only
effect is to hand back the half-open probe slot so the provider is never stuck.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Literal

from .types import Outcome

State = Literal["closed", "open", "half_open"]


@dataclass
class _ProviderState:
    state: State = "closed"
    consecutive_failures: int = 0
    # Monotonic deadline; meaningful only while ``state == "open"``.
    reopen_at: float = 0.0
    # True while a half-open probe is in flight, so a second concurrent request
    # cannot also slip through.
    probe_in_flight: bool = False


@dataclass
class CircuitBreaker:
    """Health memory for every provider the router knows about.

    ``clock`` is injectable so tests can assert cooldown behaviour without
    sleeping. It must be monotonic; ``time.monotonic`` is the default.
    """

    failure_threshold: int = 3
    reset_seconds: float = 60.0
    clock: Callable[[], float] = time.monotonic
    # Providers known up front. They start closed, so ``snapshot`` always lists
    # every provider the router can reach instead of only the ones that have
    # already been called. A counter that appears late breaks dashboards.
    providers: Sequence[str] = ()
    # Notified with the provider name every time the breaker OPENS. The trip
    # counter lives in the metrics store, so the breaker stays free of it and
    # any observer (tests, a future exporter) can plug in here.
    on_trip: Callable[[str], None] | None = None
    _providers: dict[str, _ProviderState] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.failure_threshold < 1:
            raise ValueError("failure_threshold must be at least 1")
        if self.reset_seconds <= 0:
            raise ValueError("reset_seconds must be greater than 0")
        for name in self.providers:
            self._providers.setdefault(name, _ProviderState())

    def _state_of(self, provider: str) -> _ProviderState:
        return self._providers.setdefault(provider, _ProviderState())

    def state(self, provider: str) -> State:
        """Current state, applying the cooldown transition if it has elapsed.

        This is read-only in spirit: it reports ``half_open`` as soon as the
        cooldown expired, but does not itself consume the probe slot.
        """
        entry = self._state_of(provider)
        if entry.state == "open" and self.clock() >= entry.reopen_at:
            # Cooldown over: the next caller may probe. The slot is claimed in
            # ``allows`` so that reading the state never grants permission.
            entry.state = "half_open"
            entry.probe_in_flight = False
        return entry.state

    def allows(self, provider: str) -> bool:
        """True when a request to this provider may be sent right now."""
        entry = self._state_of(provider)
        current = self.state(provider)

        if current == "closed":
            return True
        if current == "open":
            return False
        # half_open: only the first caller claims the single probe slot.
        if entry.probe_in_flight:
            return False
        entry.probe_in_flight = True
        return True

    def record(self, provider: str, outcome: Outcome) -> None:
        """Feed the observed outcome back into the health memory."""
        entry = self._state_of(provider)

        if outcome == "cancelled":
            # Client-side cancellation: the provider is not to blame. Release
            # the probe slot so a later request can still probe it.
            entry.probe_in_flight = False
            return

        if outcome == "success":
            entry.state = "closed"
            entry.consecutive_failures = 0
            entry.probe_in_flight = False
            return

        # outcome == "failure"
        entry.probe_in_flight = False
        entry.consecutive_failures += 1
        if entry.state == "half_open":
            # The probe failed: the provider is still unhealthy. Restart the
            # cooldown rather than waiting for the threshold again.
            entry.state = "open"
            entry.reopen_at = self.clock() + self.reset_seconds
            entry.consecutive_failures = 0
            self._notify_trip(provider)
            return
        if entry.consecutive_failures >= self.failure_threshold:
            entry.state = "open"
            entry.reopen_at = self.clock() + self.reset_seconds
            entry.consecutive_failures = 0
            self._notify_trip(provider)

    def _notify_trip(self, provider: str) -> None:
        if self.on_trip is not None:
            self.on_trip(provider)

    def snapshot(self) -> dict[str, dict[str, object]]:
        """Read-only view for ``/health``; never exposes anything request-scoped."""
        return {
            provider: {
                "state": self.state(provider),
                "consecutive_failures": entry.consecutive_failures,
            }
            for provider, entry in self._providers.items()
        }
