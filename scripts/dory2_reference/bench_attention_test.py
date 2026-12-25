"""CPU-only tests for attention sample accounting and GPU-clock selection."""

import contextlib
import io
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import bench_attention as bench
import bench_prefill


def line(rep=1, calls=2, start=1000, gpu=800, checksum="abc123", phase="pp", size=4096, rows=128):
    wall = gpu + 10
    pairs = (rows * size - rows * (rows - 1) // 2) * calls
    return (f"sample phase={phase} size={size} rows={rows} rep={rep} calls={calls} "
            f"query_rows={rows * calls} pairs_per_head={pairs} heads=24 "
            f"start_ms={start} end_ms={start + wall} gpu_ms={gpu} wall_ms={wall} checksum={checksum}")


class AttentionBenchTests(unittest.TestCase):
    def test_parse_valid_and_normalize(self):
        data = "\n".join([line(), line(rep=2, calls=4, start=2000, gpu=1200)])
        samples = bench.parse_samples(data, "pp", 4096, 128, 2)
        self.assertEqual([s["gpu"] / s["calls"] for s in samples], [400, 300])
        with patch.object(bench.gpu_clock, "summarize", side_effect=[(1370, 5, .8, 95), (1400, 6, .9, 99)]) as summarize:
            best, eligible = bench.select_sample(samples, ["clock"], 1370)
        self.assertEqual((best[0]["rep"], best[1:], eligible), (2, (1400, 6, .9, 99), 2))
        self.assertTrue(all(call.kwargs == {"include_utilization": True} for call in summarize.call_args_list))

    def test_reject_incomplete_inconsistent_or_corrupt_samples(self):
        cases = [
            ("", 1),
            (line() + " calls=2", 1),
            (line().replace("phase=pp", "phase=tg"), 1),
            (line().replace("query_rows=256", "query_rows=255"), 1),
            (line().replace("heads=24", "heads=12"), 1),
            (line().replace("pairs_per_head=", "other="), 1),
            (line().replace("gpu_ms=800", "gpu_ms=nan"), 1),
            (line().replace("gpu_ms=800", "gpu_ms=9999"), 1),
            (line().replace("end_ms=1810", "end_ms=1700"), 1),
            (line(checksum="xyz"), 1),
            (line() + "\n" + line(rep=2, start=1500), 2),
            (line() + "\n" + line(rep=2, start=2000, checksum="bad"), 2),
            (line() + "\n" + line(rep=3, start=2000), 2),
        ]
        for data, reps in cases:
            with self.subTest(data=data), self.assertRaises(ValueError):
                bench.parse_samples(data, "pp", 4096, 128, reps)

    def test_clock_floor_and_missing_values(self):
        samples = bench.parse_samples("\n".join(line(rep=i + 1, start=1000 + 1000 * i, gpu=800 - i * 100)
                                                 for i in range(3)), "pp", 4096, 128, 3)
        summaries = [None, (1369.99, 5, .9, 99), (1370, 5, .9, 90)]
        with patch.object(bench.gpu_clock, "summarize", side_effect=summaries):
            best, count = bench.select_sample(samples, [], 1370)
        self.assertEqual((best[0]["rep"], count), (3, 1))
        with patch.object(bench.gpu_clock, "summarize", side_effect=[None, (float("nan"), 5, .9, 90), (1400, 5, .9, 101)]):
            self.assertEqual(bench.select_sample(samples, [], 1370), (None, 0))
        with patch.object(bench.gpu_clock, "summarize", return_value=(1400, 5, .9, 100.000000086)):
            best, count = bench.select_sample(samples, [], 1370)
        self.assertEqual((best[4], count), (100.0, 3))

    def test_launcher_calls_preflight_and_records_success_only(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(sys, "path", sys.path.copy()):
            hook, log = bench.make_hook(directory, "tg", 65536, 12)
            self.assertTrue(hook.stat().st_mode & 0o100)
            with patch.object(bench_prefill, "gpu_preflight") as preflight:
                runpy.run_path(str(hook))
            preflight.assert_called_once_with("attention_tg", 65536, 12)
            self.assertEqual(log.read_text().splitlines(), ["hook_ok"])
            with patch.object(bench_prefill, "gpu_preflight", side_effect=SystemExit(1)), self.assertRaises(SystemExit):
                runpy.run_path(str(hook))
            self.assertEqual(log.read_text().splitlines(), ["hook_ok"])

    def test_one_shape_per_process_and_hook_count(self):
        events = []

        def launch(cmd, **kwargs):
            events.append(cmd)
            self.assertEqual(kwargs["env"]["RUN_SAFE_PASSTHROUGH_STDIO"], "1")
            self.assertEqual(cmd[0], str(bench.ROOT / "scripts/run_safe.sh"))
            self.assertEqual(cmd[cmd.index("--sizes") + 1], "4096")
            self.assertEqual(cmd[cmd.index("--rows") + 1], "32")
            hook = Path(cmd[cmd.index("--hook") + 1])
            with patch.object(bench_prefill, "gpu_preflight"):
                runpy.run_path(str(hook))
                runpy.run_path(str(hook))
            output = "\n".join(line(rep=i + 1, start=1000 + 1000 * i, phase="tg", rows=1)
                               for i in range(2))
            return subprocess.CompletedProcess(cmd, 0, stdout=output)

        with patch.object(bench, "gpu_preflight") as preflight, \
                patch.object(bench.gpu_clock, "observe", return_value=contextlib.nullcontext([])), \
                patch.object(bench.gpu_clock, "summarize", return_value=(1400, 5, .9, 98)), \
                patch.object(bench.subprocess, "run", side_effect=launch), patch.object(sys, "path", sys.path.copy()):
            (best, count), samples = bench.measure(Path("/bin/fake"), Path("/tmp/model"), "tg", 4096, 128, 2, 1370, 12)
        preflight.assert_called_once_with("attention_tg", 4096, 12)
        self.assertEqual((len(events), count, len(samples), best[0]["rep"]), (1, 2, 2, 1))


if __name__ == "__main__":
    unittest.main()
