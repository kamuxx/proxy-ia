"""Fase 7: configuracion de timeouts por proveedor y techo del request.

``load_settings`` se ejercita con un mapping explicito: no se lee el ``.env``
real ni se hace ninguna llamada de red.
"""

from __future__ import annotations

import unittest

from ai_router.config import load_settings


class TimeoutConfigurationTests(unittest.TestCase):
    def test_read_timeout_defaults_to_300(self) -> None:
        settings = load_settings({})

        # 300 s = la regla de cinco minutos: silencio total en no-stream.
        for name in ("nvidia", "deepseek", "google"):
            with self.subTest(provider=name):
                self.assertEqual(getattr(settings, name).read_timeout, 300.0)

    def test_timeouts_are_configurable_per_provider(self) -> None:
        settings = load_settings(
            {
                "NVIDIA_CONNECT_TIMEOUT": "5",
                "NVIDIA_READ_TIMEOUT": "120",
                "NVIDIA_FIRST_BYTE_TIMEOUT": "10",
                "NVIDIA_STREAM_GAP_TIMEOUT": "15",
            }
        )

        self.assertEqual(settings.nvidia.connect_timeout, 5.0)
        self.assertEqual(settings.nvidia.read_timeout, 120.0)
        self.assertEqual(settings.nvidia.first_byte_timeout, 10.0)
        self.assertEqual(settings.nvidia.stream_gap_timeout, 15.0)
        # The other providers keep their own defaults: no contamination.
        self.assertEqual(settings.deepseek.read_timeout, 300.0)
        self.assertEqual(settings.google.read_timeout, 300.0)

    def test_deadline_defaults_to_900(self) -> None:
        settings = load_settings({})

        self.assertEqual(settings.router_request_deadline_seconds, 900.0)

    def test_invalid_timeout_is_rejected(self) -> None:
        for value in ("abc", "0", "-5"):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "READ_TIMEOUT"):
                    load_settings({"NVIDIA_READ_TIMEOUT": value})
        with self.assertRaisesRegex(ValueError, "ROUTER_REQUEST_DEADLINE_SECONDS"):
            load_settings({"ROUTER_REQUEST_DEADLINE_SECONDS": "0"})
