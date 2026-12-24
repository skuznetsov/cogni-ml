"""Exercise GPU sampling and launch order without running a model."""

import contextlib
import io
import plistlib
import subprocess
import sys
import unittest
from unittest.mock import patch

import bench_prefill as bench


class PreflightTest(unittest.TestCase):
    def test_device_utilization(self):
        with patch.object(subprocess, "check_output") as probe:
            for value, expected in [(0, 0), (43, 43), (100, 100), (-1, None),
                                    (101, None), (True, None), ("12", None)]:
                stats = {"Device Utilization %": value, "Renderer Utilization %": 99}
                probe.return_value = plistlib.dumps([{"PerformanceStatistics": stats}])
                self.assertEqual(bench.gpu_utilization(), expected)
            for data in [b"invalid", b"<?xml version='1.0'?><plist>", plistlib.dumps([]),
                         plistlib.dumps([{}]), plistlib.dumps([{}, {}])]:
                probe.return_value = data
                self.assertIsNone(bench.gpu_utilization())
            for error in [FileNotFoundError(), subprocess.TimeoutExpired("ioreg", 3)]:
                probe.side_effect = error
                self.assertIsNone(bench.gpu_utilization())

    def benchmark(self, readings, *options):
        self.out, self.err = io.StringIO(), io.StringIO()
        self.events = []

        def launch(cmd, **kwargs):
            self.events.append(cmd[1].name)
            n = len(cmd[cmd.index("--ids") + 1].split(","))
            ms = 2 if cmd[1].name == "dory2" else 4
            line = f"sample index=0 prefill_tokens={n} decode_tokens=8 prefill_ms={ms} decode_ms={ms + 1}"
            return subprocess.CompletedProcess(cmd, 0, stdout=line)

        def sample():
            self.events.append("sample")
            return next(readings)

        def wait(seconds):
            self.events.append(seconds)

        argv = ["bench_prefill.py", "model", "ref", "--repeat", "1", "--lengths", "1", "2", *options]
        with patch.object(sys, "argv", argv), patch.object(bench, "gpu_utilization", sample), \
                patch("time.sleep", wait), patch.object(subprocess, "run", launch), \
                contextlib.redirect_stdout(self.out), contextlib.redirect_stderr(self.err):
            bench.main()

    def test_report_before_each_engine_in_both_orders(self):
        self.benchmark(iter([None, 50, 49] * 4))
        expected = []
        for engine in ["dory2", "ref", "ref", "dory2"]:
            expected.extend(["sample", 1, "sample", 1, "sample", engine])
        self.assertEqual(self.events, expected)
        self.assertEqual(self.err.getvalue().count("device_pct=unknown,50,49"), 4)
        self.assertIn("engine=native tokens=1", self.err.getvalue())
        self.assertIn("engine=reference tokens=2", self.err.getvalue())
        self.assertNotIn("device_pct", self.out.getvalue())
        rows = self.out.getvalue().splitlines()[1:]
        self.assertEqual([row.split()[1:8] for row in rows],
                         [["2.000", "2.000", "4.000", "4.000", "2.000", "3.000", "5.000"]] * 2)

    def test_requires_three_fresh_readings_after_a_busy_sample(self):
        self.benchmark(iter([1, 1, 98, 0, 0, 30] * 4), "--max-gpu-pct", "30")
        self.assertEqual(self.err.getvalue().count("device_pct=1,1,98,0,0,30"), 4)
        self.assertEqual(self.events.count("sample"), 24)

    def test_limit_accepts_equality_but_rechecks_the_second_launch(self):
        for bad in [[31, 0, 0], [0, None, 0], [0, 0, 31]]:
            with self.assertRaisesRegex(SystemExit, "reference"):
                self.benchmark(iter([30, 30, 30] + bad * 2), "--max-gpu-pct", "30")
            self.assertEqual(self.events, ["sample", 1, "sample", 1, "sample", "dory2",
                                           "sample"] + [1, "sample"] * 5)
            self.assertEqual(len(self.out.getvalue().splitlines()), 1)


if __name__ == "__main__":
    unittest.main()
