"""Fase 5: presentación de logs del lanzador, sin llamadas a proveedores."""

from __future__ import annotations

import io
import logging
import unittest

import nvidia_proxy


class LauncherLoggingTests(unittest.TestCase):
    def make_logger(self, stream: io.StringIO, use_colors: bool) -> logging.Logger:
        handler = nvidia_proxy.create_log_handler(stream, use_colors=use_colors)
        logger = logging.getLogger(f"phase5-colors-{id(stream)}")
        logger.setLevel(logging.INFO)
        logger.propagate = False
        logger.addHandler(handler)
        self.addCleanup(handler.close)
        self.addCleanup(logger.handlers.remove, handler)
        return logger

    def test_custom_logs_use_the_same_level_colors_as_uvicorn(self) -> None:
        stream = io.StringIO()
        logger = self.make_logger(stream, use_colors=True)

        logger.info("modelo=nvidia-model intento=1/3")
        logger.warning("reintento 1/2")

        output = stream.getvalue()
        self.assertIn("\x1b[32mINFO\x1b[0m", output)
        self.assertIn("\x1b[33mWARNING\x1b[0m", output)
        self.assertIn("modelo=nvidia-model intento=1/3", output)
        self.assertIn("reintento 1/2", output)

    def test_logs_remain_plain_when_colors_are_disabled(self) -> None:
        stream = io.StringIO()
        logger = self.make_logger(stream, use_colors=False)

        logger.info("modelo=nvidia-model")

        output = stream.getvalue()
        self.assertIn("[INFO:", output)
        self.assertIn("modelo=nvidia-model", output)
        self.assertNotIn("\x1b[", output)


if __name__ == "__main__":
    unittest.main()
