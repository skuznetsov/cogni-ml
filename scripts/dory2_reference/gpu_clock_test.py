"""Deterministic tests for GPU-clock accounting and observer cleanup."""

import io
import plistlib
import signal
import subprocess
import threading
import unittest
from unittest.mock import Mock, patch

import gpu_clock as clock


def record(end, active=1.0, freq=808, duration=100):
    elapsed = round(duration * 1_000_000)
    return {"received_ms": end, "elapsed_ns": elapsed, "idle_ratio": 1.0 - active,
            "freq_hz": freq if active else 0,
            "dvfm_states": [{"freq": freq, "used_ns": round(elapsed * active)}]}


def plist():
    return {"is_delta": True, "elapsed_ns": 100_000_000,
            "gpu": {"freq_hz": 808, "idle_ratio": 0,
                    "dvfm_states": [{"freq": 808, "used_ns": 100_000_000}]}}


class GPUClockTests(unittest.TestCase):
    def test_weighted_mean_and_complete_intervals(self):
        samples = [record(1100 + 100 * i, 1 if i % 2 else 0.5,
                          808 if i % 2 else 968) for i in range(10)]
        mean, count, coverage = clock.summarize(samples, 1000, 2000)
        selected = samples[1:9]
        weights = [1 - s["idle_ratio"] for s in selected]
        expected = sum(w * s["freq_hz"] for w, s in zip(weights, selected)) / sum(weights)
        self.assertAlmostEqual(mean, expected)
        self.assertEqual(count, 8)
        self.assertAlmostEqual(coverage, 0.8)
        self.assertEqual(clock.summarize(samples, 1000, 2000, include_utilization=True),
                         (mean, count, coverage, 75.0))

    def test_dvfm_states_cross_check_and_units(self):
        s = record(1100)
        s["dvfm_states"] = [{"freq": 808, "used_ns": 25_000_000},
                            {"freq": 968, "used_ns": 75_000_000}]
        s["freq_hz"] = 928
        self.assertEqual(clock._metrics(s), (100, 1, 928))
        for bad in (928_000_000, 444, float("nan")):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                clock._metrics(dict(s, freq_hz=bad))
        with self.assertRaises(ValueError):
            clock._metrics(dict(s, idle_ratio=0.5))

    def test_sparse_idle_and_invalid_windows(self):
        samples = [record(1100 + 100 * i) for i in range(10)]
        self.assertIsNone(clock.summarize(samples[:4], 1000, 2000))
        self.assertIsNone(clock.summarize([record(1100 + 100 * i, 0) for i in range(10)], 1000, 2000))
        self.assertIsNone(clock.summarize(samples[:4] + samples[5:], 1000, 2000))
        self.assertIsNone(clock.summarize(samples[:4] + [samples[3]] + samples[4:], 1000, 2000))
        self.assertIsNone(clock.summarize(samples[2:], 1000, 2000))
        self.assertIsNone(clock.summarize(samples[:8], 1000, 2000))
        self.assertIsNone(clock.summarize(samples, float("nan"), 2000))
        self.assertIsNone(clock.summarize(samples, 2000, 1000))
        bad = samples.copy()
        bad[4] = {"received_ms": 1500, "invalid": True}
        self.assertIsNone(clock.summarize(bad, 1000, 2000))

    def test_anomalies_outside_window_do_not_poison_phase(self):
        samples = [record(1100 + 100 * i) for i in range(10)]
        outside = [{"received_ms": 400, "invalid": True},
                   {"received_ms": 600, "elapsed_ns": 999_000_000}]
        after = [{"received_ms": 2300, "invalid": True},
                 {"received_ms": 2400, "elapsed_ns": -1}]
        self.assertEqual(clock.summarize(outside + samples + after, 1000, 2000),
                         clock.summarize(samples, 1000, 2000))

    def test_reader_timestamps_closing_tag_before_next_separator(self):
        data = plistlib.dumps(plist())
        chunks = [data[:100], data[100:] + b"\0" + data[:40], data[40:], b""]
        stream = Mock()
        stream.read.side_effect = chunks
        samples, errors = [], []
        ready, stopping = threading.Event(), threading.Event()
        stopping.set()
        stamps = iter([1000, 1100, 1200])
        clock._read_samples(stream, samples, errors, ready, stopping, lambda: next(stamps))
        self.assertTrue(ready.is_set())
        self.assertEqual(errors, [])
        self.assertEqual([s["received_ms"] for s in samples], [1100, 1200])
        self.assertEqual(clock._metrics(samples[0]), (100, 1, 808))

    def test_reader_marks_malformed_and_unexpected_eof(self):
        stream = io.BytesIO(b'<?xml version="1.0"?><plist><dict></plist>\0' +
                            plistlib.dumps([]) + plistlib.dumps(plist()) + b"incomplete")
        samples, errors = [], []
        ready, stopping = threading.Event(), threading.Event()
        clock._read_samples(stream, samples, errors, ready, stopping, lambda: 1000)
        self.assertEqual(errors, [])
        self.assertEqual([bool(s.get("invalid")) for s in samples], [True, True, False, True])
        self.assertTrue(ready.is_set())

    def test_stop_escalates_and_reaps(self):
        process = Mock()
        process.poll.return_value = None
        process.wait.side_effect = [subprocess.TimeoutExpired("sudo", 3),
                                    subprocess.TimeoutExpired("sudo", 3), 0]
        clock._stop(process)
        self.assertEqual(process.send_signal.call_args_list[0].args, (signal.SIGTERM,))
        self.assertEqual(process.send_signal.call_args_list[1].args, (signal.SIGINT,))
        process.kill.assert_called_once()
        self.assertEqual(process.wait.call_count, 3)

    def test_context_cleans_up_on_body_and_startup_errors(self):
        for valid in (True, False):
            with self.subTest(valid=valid):
                process = Mock()
                process.stdout = io.BytesIO(plistlib.dumps(plist()) if valid else b"bad plist")
                process.poll.return_value = None
                with patch.object(clock.subprocess, "Popen", return_value=process), \
                        patch.object(clock, "_stop") as stop:
                    with self.assertRaises(RuntimeError):
                        with clock.observe():
                            raise RuntimeError("benchmark failure")
                    stop.assert_called_once_with(process)
                    self.assertTrue(process.stdout.closed)


if __name__ == "__main__":
    unittest.main()
