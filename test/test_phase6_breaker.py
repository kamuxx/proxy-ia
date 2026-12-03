"""Phase 6, F6-T2: three-state circuit breaker per provider.

The contract under test is deliberately small: ``allows(name)`` answers "may I
send to this provider right now?" and ``record(name, outcome)`` reports what
happened. The interesting part is the boundary between the three outcomes:

* ``"failure"``  - the provider is at fault, count it.
* ``"success"``  - the provider is healthy, forget accumulated failures.
* ``"cancelled"``- the *client* left; the provider is innocent. It must neither
  open the breaker nor leave a half-open probe slot dangling.
"""

import unittest

from ai_router.breaker import CircuitBreaker


class FakeClock:
    """Injectable time so cooldown behaviour is asserted, not slept through."""

    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def make_breaker(threshold: int = 3, reset_seconds: float = 60.0):
    clock = FakeClock()
    breaker = CircuitBreaker(
        failure_threshold=threshold,
        reset_seconds=reset_seconds,
        clock=clock,
    )
    return breaker, clock


class BreakerCancelledOutcomeTests(unittest.TestCase):
    def test_cancelled_outcomes_never_open_the_breaker(self) -> None:
        breaker, _ = make_breaker()
        for _ in range(10):
            breaker.record("nvidia", "cancelled")
        self.assertEqual(breaker.state("nvidia"), "closed")
        self.assertTrue(breaker.allows("nvidia"))

    def test_cancelled_probe_releases_the_half_open_slot(self) -> None:
        breaker, clock = make_breaker()
        for _ in range(3):
            breaker.record("google", "failure")
        self.assertEqual(breaker.state("google"), "open")

        clock.advance(60.0)
        # The cooldown elapsed: exactly one probe is allowed through.
        self.assertTrue(breaker.allows("google"))
        self.assertEqual(breaker.state("google"), "half_open")
        self.assertFalse(breaker.allows("google"))

        # The probe was a client disconnect. The provider stays suspect, but the
        # single-probe slot must be free again or the provider is stuck forever.
        breaker.record("google", "cancelled")
        self.assertEqual(breaker.state("google"), "half_open")
        self.assertTrue(breaker.allows("google"))


class BreakerFailureTests(unittest.TestCase):
    def test_breaker_opens_after_threshold_consecutive_failures(self) -> None:
        breaker, _ = make_breaker()
        breaker.record("deepseek", "failure")
        breaker.record("deepseek", "failure")
        self.assertEqual(breaker.state("deepseek"), "closed")
        self.assertTrue(breaker.allows("deepseek"))

        breaker.record("deepseek", "failure")
        self.assertEqual(breaker.state("deepseek"), "open")
        self.assertFalse(breaker.allows("deepseek"))

    def test_a_success_resets_the_consecutive_failure_counter(self) -> None:
        breaker, _ = make_breaker()
        breaker.record("nvidia", "failure")
        breaker.record("nvidia", "failure")
        breaker.record("nvidia", "success")
        breaker.record("nvidia", "failure")
        breaker.record("nvidia", "failure")
        # Two failures after the reset are not three consecutive ones.
        self.assertEqual(breaker.state("nvidia"), "closed")
        self.assertTrue(breaker.allows("nvidia"))

    def test_open_breaker_stays_open_until_cooldown_elapses(self) -> None:
        breaker, clock = make_breaker()
        for _ in range(3):
            breaker.record("nvidia", "failure")

        clock.advance(59.9)
        self.assertFalse(breaker.allows("nvidia"))
        self.assertEqual(breaker.state("nvidia"), "open")

        clock.advance(0.2)
        self.assertTrue(breaker.allows("nvidia"))
        self.assertEqual(breaker.state("nvidia"), "half_open")

    def test_successful_probe_closes_the_breaker(self) -> None:
        breaker, clock = make_breaker()
        for _ in range(3):
            breaker.record("google", "failure")
        clock.advance(60.0)

        self.assertTrue(breaker.allows("google"))
        breaker.record("google", "success")
        self.assertEqual(breaker.state("google"), "closed")
        self.assertTrue(breaker.allows("google"))

    def test_failed_probe_reopens_and_restarts_the_cooldown(self) -> None:
        breaker, clock = make_breaker()
        for _ in range(3):
            breaker.record("google", "failure")
        clock.advance(60.0)
        self.assertTrue(breaker.allows("google"))

        breaker.record("google", "failure")
        self.assertEqual(breaker.state("google"), "open")
        self.assertFalse(breaker.allows("google"))

        clock.advance(59.9)
        self.assertFalse(breaker.allows("google"))
        clock.advance(0.2)
        self.assertTrue(breaker.allows("google"))


class BreakerIsolationTests(unittest.TestCase):
    def test_providers_do_not_share_breaker_state(self) -> None:
        breaker, _ = make_breaker()
        for _ in range(3):
            breaker.record("nvidia", "failure")
        self.assertEqual(breaker.state("nvidia"), "open")
        self.assertEqual(breaker.state("deepseek"), "closed")
        self.assertTrue(breaker.allows("deepseek"))

    def test_unknown_provider_starts_closed(self) -> None:
        breaker, _ = make_breaker()
        self.assertEqual(breaker.state("never-seen"), "closed")
        self.assertTrue(breaker.allows("never-seen"))


if __name__ == "__main__":
    unittest.main()
