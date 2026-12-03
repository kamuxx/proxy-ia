"""Small in-memory operational counters; no prompts or responses are retained."""

from dataclasses import asdict, dataclass, fields, replace
from typing import Any

from .types import Outcome, UsageMetrics


@dataclass
class ProviderMetrics:
    attempts: int = 0
    successes: int = 0
    failures: int = 0
    # A client that hangs up is neither a success nor a provider failure, so it
    # gets its own counter. Folding it into `failures` made the health panel lie.
    cancelled: int = 0
    streams: int = 0
    stream_errors: int = 0
    # Times this provider's breaker opened. One trip can skip many requests,
    # so trips and skips are different questions and need different counters.
    breaker_trips: int = 0
    tokens: UsageMetrics | None = None

    def __post_init__(self) -> None:
        if self.tokens is None:
            self.tokens = UsageMetrics()


class MetricsStore:
    """Aggregate counters for one application instance.

    FastAPI runs these synchronous operations in the event loop. There are no
    awaits during an update, so concurrent requests cannot interleave a sum.
    """

    def __init__(self, providers: list[str] | tuple[str, ...]):
        self._providers = {name: ProviderMetrics() for name in providers}
        self._failovers = 0
        self._breaker_skips = 0

    def start(self, provider: str, stream: bool) -> None:
        metrics = self._providers[provider]
        metrics.attempts += 1
        if stream:
            metrics.streams += 1

    def finish(self, provider: str, outcome: Outcome, stream: bool) -> None:
        """Register how one upstream attempt ended.

        Three outcomes, not two: "success" adds to successes, "failure" is a
        real provider error (and a stream error when streaming), and
        "cancelled" is the client leaving, which must not punish the provider.
        """
        metrics = self._providers[provider]
        if outcome == "success":
            metrics.successes += 1
        elif outcome == "cancelled":
            metrics.cancelled += 1
        else:
            metrics.failures += 1
            if stream:
                metrics.stream_errors += 1

    def add_usage(self, provider: str, usage: UsageMetrics) -> None:
        totals = self._providers[provider].tokens
        assert totals is not None
        additions = {}
        for field in fields(UsageMetrics):
            value = getattr(usage, field.name)
            if value is None:
                continue
            previous = getattr(totals, field.name)
            # None means "not reported yet"; it must not become a fake zero.
            additions[field.name] = value if previous is None else previous + value
        # UsageMetrics is immutable so accidental mutation elsewhere is impossible.
        self._providers[provider].tokens = replace(totals, **additions)

    def failover(self) -> None:
        self._failovers += 1

    def breaker_trip(self, provider: str) -> None:
        """The breaker for ``provider`` just opened."""
        metrics = self._providers.get(provider)
        if metrics is not None:
            metrics.breaker_trips += 1

    def breaker_skip(self) -> None:
        """One configured provider was left out of a request because it is open."""
        self._breaker_skips += 1

    def snapshot(self) -> dict[str, Any]:
        """Return a fresh dictionary so callers cannot mutate the live totals."""
        return {
            "failovers": self._failovers,
            "breaker_skips": self._breaker_skips,
            "providers": {
                name: asdict(metrics) for name, metrics in self._providers.items()
            },
        }
