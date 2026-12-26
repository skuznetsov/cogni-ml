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


def idle_preflight(engine, size, limit):
    print(f"# gpu_before engine={engine} tokens={size} device_pct=1,2,3", file=sys.stderr)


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
            (line().replace("gpu_ms=800", "gpu_ms=8_00"), 1),
            (line().replace("gpu_ms=800", "gpu_ms=9999"), 1),
            (line().replace("end_ms=1810", "end_ms=1700"), 1),
            (line(checksum="xyz"), 1),
            (line(checksum="00abc"), 1),
            (line() + " extra=1", 1),
            (line().replace("calls=2", "calls=+2"), 1),
            (" " + line(), 1),
            (line().replace("sample ", "sample\t", 1), 1),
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
            with patch.object(bench_prefill, "gpu_preflight", side_effect=idle_preflight):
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

    def test_p8_option_bounds(self):
        self.assertEqual(bench.phases_for("tg", 128, None), ("tg",))
        self.assertEqual(bench.phases_for("tg", 129, 0), ("tg", "tg-p8"))
        self.assertEqual(bench.phases_for("tg", 129, 127), ("tg", "tg-p8"))
        self.assertEqual(bench.phases_for("tg", 4096, 1024, True), ("tg", "tg-p8-refined"))
        self.assertEqual(bench.phases_for("tg", 4096, 1024, wide=True), ("tg", "tg-p8-wide"))
        self.assertEqual(bench.phases_for("tg", 4096, 1024, True, wide=True), ("tg", "tg-p8-wide-refined"))
        with self.assertRaises(ValueError):
            bench.phases_for("tg", 4096, None, wide=True)
        with self.assertRaises(ValueError):
            bench.phases_for("tg", 4096, None, True)
        for phase, size, hot in (("pp", 4096, 0), ("tg", 128, 0), ("tg", 129, -1), ("tg", 129, 128)):
            with self.subTest(phase=phase, size=size, hot=hot), self.assertRaises(ValueError):
                bench.phases_for(phase, size, hot)

    def test_paired_series_rejects_invalid_phase_order_or_checksum(self):
        lines = [line(rep=i % 2 + 1, start=1000 + i * 1000, phase=phase, rows=1, checksum=checksum)
                 for i, (phase, checksum) in enumerate((("tg", "abc123"), ("tg", "abc123"),
                                                       ("tg-p8", "def456"), ("tg-p8", "def456")))]
        parsed = bench.parse_series("\n".join(lines), ("tg", "tg-p8"), 4096, 1, 2)
        self.assertEqual([s["checksum"] for s in parsed["tg-p8"]], ["def456", "def456"])
        cases = [lines[:-1], lines + [lines[-1]], [lines[0], lines[2], lines[1], lines[3]],
                 [*lines[:3], lines[3].replace("def456", "abc123")],
                 [*lines[:2], lines[2].replace("tg-p8", "tg-p4"), lines[3]],
                 [*lines[:2], lines[2].replace("start_ms=3000", "start_ms=1500"), lines[3]]]
        for case in cases:
            with self.subTest(case=case), self.assertRaises(ValueError):
                bench.parse_series("\n".join(case), ("tg", "tg-p8"), 4096, 1, 2)

    def test_hooks_and_p8_setup_are_strict(self):
        record = "# gpu_before engine=attention_tg tokens=129 device_pct=unknown,15,1,2,3\nhook_ok\n"
        hooks = bench.validate_hooks(record * 4, "tg", 129, 12, ("tg", "tg-p8"), 2)
        self.assertEqual([(phase, rep) for phase, rep, _ in hooks],
                         [("tg", 1), ("tg", 2), ("tg-p8", 1), ("tg-p8", 2)])
        for log in (record * 2, record * 4 + "hook_ok\n", (record * 4).replace("tokens=129", "tokens=128"),
                    (record * 4).replace("1,2,3", "1,13,3"), (record * 4).replace("hook_ok", "failed"),
                    (record * 4).replace("unknown,15,1,2,3", "1,2,3,4")):
            with self.subTest(log=log), self.assertRaises(ValueError):
                bench.validate_hooks(log, "tg", 129, 12, ("tg", "tg-p8"), 2)
        setup = "p8_hot=127 packed_bytes=2304 pack_ms=1.25"
        bench.validate_p8_setup(setup, 129, 127)
        bench.validate_p8_setup(setup.replace("2304", "2560"), 129, 127, wide=True)
        with self.assertRaises(ValueError):
            bench.validate_p8_setup(setup, 129, 127, wide=True)
        for output in ("", setup + "\n" + setup, setup.replace("127", "126"),
                       setup.replace("2304", "2560"), setup.replace("2304", "4608"), setup.replace("1.25", "nan"),
                       setup.replace("1.25", "1_25"), setup + " extra=1"):
            with self.subTest(output=output), self.assertRaises(ValueError):
                bench.validate_p8_setup(output, 129, 127)

    def test_paired_measure_selects_clocks_independently(self):
        def launch(cmd, **kwargs):
            self.assertEqual(cmd[-2:], ["--p8-hot", "1024"])
            hook = Path(cmd[cmd.index("--hook") + 1])
            with patch.object(bench_prefill, "gpu_preflight", side_effect=idle_preflight):
                for _ in range(4):
                    runpy.run_path(str(hook))
            output = [f"p8_hot=1024 packed_bytes={(4096 - 1 - 1024) * 2304} pack_ms=5"]
            for i, phase in enumerate(("tg", "tg", "tg-p8", "tg-p8")):
                output.append(line(rep=i % 2 + 1, start=1000 + 1000 * i, gpu=700 + i % 2 * 100,
                                   phase=phase, rows=1, checksum="abc" if phase == "tg" else "def"))
            return subprocess.CompletedProcess(cmd, 0, stdout="\n".join(output))

        def summarize(clock, start, end, **kwargs):
            return (1400 if start in (2000, 3000) else 1300, 5, .9, 98)

        with patch.object(bench, "gpu_preflight"), \
                patch.object(bench.gpu_clock, "observe", return_value=contextlib.nullcontext([])), \
                patch.object(bench.gpu_clock, "summarize", side_effect=summarize), \
                patch.object(bench.subprocess, "run", side_effect=launch), patch.object(sys, "path", sys.path.copy()), \
                contextlib.redirect_stderr(io.StringIO()):
            series = bench.measure_series(Path("/bin/fake"), Path("/tmp/model"), "tg", 4096, 128, 2, 1370, 12, 1024)
        self.assertEqual((series["tg"][0][0][0]["rep"], series["tg"][0][1]), (2, 1))
        self.assertEqual((series["tg-p8"][0][0][0]["rep"], series["tg-p8"][0][1]), (1, 1))

    def test_cli_rejects_invalid_p8_and_reports_each_phase(self):
        base = ["bench", "--model", "/tmp/model", "--sizes", "129,256"]
        for options in (("--phase", "tg", "--p8-refine"),
                        ("--phase", "tg", "--p8-wide"),
                        ("--phase", "pp", "--p8-hot", "0"),
                        ("--phase", "tg", "--p8-hot", "128"),
                        ("--phase", "tg", "--p8-hot", "-1"),
                        ("--phase", "tg", "--p8-hot", "1", "--sizes", "128,256")):
            with self.subTest(options=options), patch.object(sys, "argv", base + list(options)), \
                    contextlib.redirect_stderr(io.StringIO()), patch.object(bench, "measure_series") as measure, \
                    self.assertRaises(SystemExit):
                bench.main()
            measure.assert_not_called()

        sample = dict(rep=1, calls=2, gpu=10, checksum="abc")
        result = {"tg": ((None, 0), [sample]),
                  "tg-p8": (((sample, 1400, 5, .9, 98), 1), [sample])}
        with patch.object(sys, "argv", base + ["--phase", "tg", "--p8-hot", "0"]), \
                patch.object(bench, "measure_series", return_value=result) as measure, \
                contextlib.redirect_stdout(io.StringIO()) as out, contextlib.redirect_stderr(io.StringIO()) as err:
            self.assertEqual(bench.main(), 1)
        self.assertEqual([call.args[3] for call in measure.call_args_list], [129, 256])
        self.assertEqual([call.args[-1] for call in measure.call_args_list], [0, 0])
        self.assertEqual(out.getvalue().count("phase=tg-p8"), 2)
        self.assertIn("p8_hot=0", out.getvalue())
        self.assertEqual(err.getvalue().count("no eligible clock phase=tg "), 2)


if __name__ == "__main__":
    unittest.main()
