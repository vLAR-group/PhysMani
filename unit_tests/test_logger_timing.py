"""Preserve timer behavior without accessing a real GPU."""

import importlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from physmani_bench.logger import BenchmarkLogger


class LoggerTimingTest(unittest.TestCase):
    logger_class = BenchmarkLogger

    def test_disabled_timing_does_not_access_clock_or_cuda(self):
        module = importlib.import_module(
            self.logger_class.tik.__module__
        )

        with tempfile.TemporaryDirectory() as directory:
            logger = self.logger_class(
                Path(directory), bool_enable=False
            )

            with patch.object(
                module.torch.cuda, "is_available"
            ) as available, patch.object(
                module.torch.cuda, "synchronize"
            ) as synchronize, patch.object(
                module.time, "time"
            ) as clock:
                logger.tik("render")
                logger.tok("render")

            available.assert_not_called()
            synchronize.assert_not_called()
            clock.assert_not_called()
            self.assertEqual(logger._t0_dict, {})
            self.assertEqual(logger._data, {})

    def test_cuda_timing_synchronizes_before_clock_and_accumulates(self):
        module = importlib.import_module(
            self.logger_class.tik.__module__
        )
        events = []
        timestamps = iter([10.0, 10.25, 20.0, 20.5])

        def synchronize():
            events.append("synchronize")

        def read_clock():
            events.append("clock")
            return next(timestamps)

        with tempfile.TemporaryDirectory() as directory:
            logger = self.logger_class(
                Path(directory), bool_enable=True
            )

            with patch.object(
                module.torch.cuda,
                "is_available",
                return_value=True,
            ), patch.object(
                module.torch.cuda,
                "synchronize",
                side_effect=synchronize,
            ), patch.object(
                module.time,
                "time",
                side_effect=read_clock,
            ):
                logger.tik("render")
                logger.tok("render")
                self.assertEqual(logger._t0_dict, {})

                logger.tik("render")
                logger.tok("render")
                self.assertEqual(logger._t0_dict, {})

            self.assertEqual(
                events,
                ["synchronize", "clock"] * 4,
            )
            self.assertEqual(
                logger._data,
                {"time_render": [0.25, 0.5]},
            )


if __name__ == "__main__":
    unittest.main()
