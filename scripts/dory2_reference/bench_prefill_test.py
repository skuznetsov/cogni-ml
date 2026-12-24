"""Exercise phase selection, clock attribution and launch order without a model."""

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

    def benchmark(self, readings, *options, samples=None):
        self.out, self.err = io.StringIO(), io.StringIO()
        self.events = []

        def launch(cmd, **kwargs):
            self.events.append(cmd[1].name)
            n = len(cmd[cmd.index("--ids") + 1].split(","))
            ms = 2 if cmd[1].name == "dory2" else 4
            line = f"sample index=0 prefill_tokens={n} decode_tokens=8 prefill_ms={ms} decode_ms={ms + 1}"
            if samples:
                line = "\n".join(row.format(n=n, scale=ms) for row in samples)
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

    def test_best_phases_can_come_from_different_iterations(self):
        rows = [
            "warmup index=-1 prefill_tokens={n} decode_tokens=8 prefill_ms=1 decode_ms=1",
            "sample index=0 prefill_tokens={n} decode_tokens=8 prefill_ms={scale} decode_ms=7",
            "sample index=1 prefill_tokens={n} decode_tokens=8 prefill_ms=9 decode_ms=6",
            "sample index=2 prefill_tokens={n} decode_tokens=8 prefill_ms=8 decode_ms={scale}",
        ]
        self.benchmark(iter([0] * 12), "--repeat", "3", samples=rows)
        fields = self.out.getvalue().splitlines()[1].split()
        self.assertEqual(fields[1:8], ["2.000", "8.000", "4.000", "8.000", "2.000", "2.000", "4.000"])
        self.assertEqual(fields[8:12], ["500.00", "250.00", "4000.00", "2000.00"])
        self.assertIn("phase=prefill index=0", self.err.getvalue())
        self.assertIn("phase=decode index=2", self.err.getvalue())

    def test_clock_is_from_the_winning_phase_only(self):
        rows = [
            "sample index=0 prefill_tokens={n} decode_tokens=8 prefill_ms=1000 decode_ms=3000 "
            "start_ns=1000000000 split_ns=2000000000 end_ns=5000000000",
            "sample index=1 prefill_tokens={n} decode_tokens=8 prefill_ms=2000 decode_ms=1500 "
            "start_ns=6000000000 split_ns=8000000000 end_ns=9500000000",
        ]
        with patch("gpu_clock.observe", side_effect=lambda: contextlib.nullcontext([])), \
                patch("gpu_clock.summarize", side_effect=[(1300.0, 8, 0.8), None] * 4) as summarize:
            self.benchmark(iter([0] * 12), "--repeat", "2", "--gpu-clock", samples=rows)
            self.assertEqual([call.args[1:] for call in summarize.call_args_list],
                             [(1000.0, 2000.0), (8000.0, 9500.0)] * 4)
        self.assertEqual(self.err.getvalue().count("gpu_mhz=1300.0"), 4)
        self.assertEqual(self.err.getvalue().count("gpu_mhz=unknown"), 4)

    def test_clock_floor_filters_before_ranking_each_phase(self):
        rows = [
            "sample index=0 prefill_tokens={n} decode_tokens=8 prefill_ms=1000 decode_ms=2000 "
            "start_ns=1000000000 split_ns=2000000000 end_ns=4000000000",
            "sample index=1 prefill_tokens={n} decode_tokens=8 prefill_ms=2000 decode_ms=1000 "
            "start_ns=5000000000 split_ns=7000000000 end_ns=8000000000",
            "sample index=2 prefill_tokens={n} decode_tokens=8 prefill_ms=3000 decode_ms=3000 "
            "start_ns=9000000000 split_ns=12000000000 end_ns=15000000000",
        ]
        floor, high, low = (1370.0, 9, 0.9), (1398.0, 9, 0.9), (1369.99, 9, 0.9)
        # Native loses the fastest prefill to the floor and the fastest
        # decode to a sampling gap. The reference accepts all phases.
        native = [low, floor, high, high, None, high]
        reference = [high] * 6
        with patch("gpu_clock.observe", side_effect=lambda: contextlib.nullcontext([])), \
                patch("gpu_clock.summarize", side_effect=native + reference * 2 + native):
            self.benchmark(iter([0] * 12), "--repeat", "3", "--gpu-clock", "--min-gpu-mhz", "1370", samples=rows)
        for line in self.out.getvalue().splitlines()[1:]:
            fields = line.split()
            self.assertEqual(fields[1:8], ["2000.000", "2500.000", "1000.000", "2000.000", "0.500",
                                           "2000.000", "1000.000"])
            self.assertEqual(fields[10:], ["4.00", "8.00", "2500.000", "2000.000"])
        self.assertIn("engine=native tokens=1 phase=prefill index=1 ms=2000.000 tps=0.50 gpu_mhz=1370.0",
                      self.err.getvalue())
        self.assertIn("engine=native tokens=2 phase=decode index=0", self.err.getvalue())
        self.assertEqual(self.err.getvalue().count("eligible=2/3"), 4)
        self.assertEqual(self.err.getvalue().count("eligible=3/3"), 4)

    def test_clock_floor_refuses_an_empty_phase(self):
        row = ("sample index=0 prefill_tokens={n} decode_tokens=8 prefill_ms=1000 decode_ms=2000 "
               "start_ns=1000000000 split_ns=2000000000 end_ns=4000000000")
        for rejected in [None, (1369.0, 9, 0.9)]:
            with patch("gpu_clock.observe", return_value=contextlib.nullcontext([])), \
                    patch("gpu_clock.summarize", side_effect=[(1398.0, 9, 0.9), rejected]), \
                    self.assertRaisesRegex(SystemExit, "native.*tokens=1.*phase=decode.*1370"):
                self.benchmark(iter([0] * 3), "--gpu-clock", "--min-gpu-mhz", "1370", samples=[row])
            self.assertNotIn("phase=decode", self.err.getvalue())
            self.assertEqual(len(self.out.getvalue().splitlines()), 1)

    def test_clock_floor_requires_opt_in_and_a_positive_finite_value(self):
        for options in [("--min-gpu-mhz", "1370")] + [
                ("--gpu-clock", "--min-gpu-mhz", value) for value in ["nan", "inf", "0", "-1"]]:
            with self.assertRaises(SystemExit) as error:
                self.benchmark(iter([]), *options)
            self.assertEqual(error.exception.code, 2)
            self.assertIn("--min-gpu-mhz", self.err.getvalue())
            self.assertEqual(self.events, [])

    def test_refuse_stale_or_inconsistent_timestamps(self):
        for stamps in ["", "start_ns=1 split_ns=2 end_ns=3",
                       "start_ns=2000000 split_ns=1000000 end_ns=4000000"]:
            row = "sample index=0 prefill_tokens={n} decode_tokens=8 prefill_ms=2 decode_ms=3 " + stamps
            with patch("gpu_clock.observe", return_value=contextlib.nullcontext([])), \
                    self.assertRaisesRegex(ValueError, "clock"):
                self.benchmark(iter([0] * 3), "--gpu-clock", samples=[row])

    def test_reject_overlapping_repetitions(self):
        rows = [
            f"sample index={i} prefill_tokens={{n}} decode_tokens=8 prefill_ms=2 decode_ms=3 "
            "start_ns=1000000 split_ns=3000000 end_ns=6000000" for i in range(2)
        ]
        with patch("gpu_clock.observe", return_value=contextlib.nullcontext([])), \
                self.assertRaisesRegex(ValueError, "Overlapping"):
            self.benchmark(iter([0] * 3), "--repeat", "2", "--gpu-clock", samples=rows)

    def test_no_privileged_sampler_by_default(self):
        with patch("gpu_clock.observe") as observe:
            self.benchmark(iter([0] * 12))
        observe.assert_not_called()
        self.assertNotIn("gpu_mhz", self.err.getvalue())

    def test_limit_accepts_equality_but_rechecks_the_second_launch(self):
        for bad in [[31, 0, 0], [0, None, 0], [0, 0, 31]]:
            with self.assertRaisesRegex(SystemExit, "reference"):
                self.benchmark(iter([30, 30, 30] + bad * 2), "--max-gpu-pct", "30")
            self.assertEqual(self.events, ["sample", 1, "sample", 1, "sample", "dory2",
                                           "sample"] + [1, "sample"] * 5)
            self.assertEqual(len(self.out.getvalue().splitlines()), 1)


if __name__ == "__main__":
    unittest.main()
