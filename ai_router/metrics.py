"""Small in-memory operational counters; no prompts or responses are retained."""

from dataclasses import asdict, dataclass, fields, replace
from typing import Any

from .types import UsageMetrics


@dataclass
class ProviderMetrics:
    attempts: int = 0
    successes: int = 0
    failures: int = 0
    streams: int = 0
    stream_errors: int = 0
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

    def start(self, provider: str, stream: bool) -> None:
        metrics = self._providers[provider]
        metrics.attempts += 1
        if stream:
            metrics.streams += 1

    def finish(self, provider: str, success: bool, stream: bool) -> None:
        metrics = self._providers[provider]
        if success:
            metrics.successes += 1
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

    def snapshot(self) -> dict[str, Any]:
        """Return a fresh dictionary so callers cannot mutate the live totals."""
        return {
            "failovers": self._failovers,
            "providers": {
                name: asdict(metrics) for name, metrics in self._providers.items()
            },
        }
