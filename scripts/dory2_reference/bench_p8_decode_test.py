"""Check free-running decode accounting without starting Metal."""

import contextlib
import hashlib
import io
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import call, patch

import bench_p8_decode as bench


def series():
    return """prefill_tokens=16384 phase=dense seed=9 hot=1024 protect=2
sample phase=dense size=16384 rows=1 rep=1 calls=2 start_ms=1000 end_ms=1800 wall_ms=800 checksum=1000001
output rep=1 seed=9 ids=1,2 checksum=1000001
sample phase=dense size=16384 rows=1 rep=2 calls=2 start_ms=2200 end_ms=2900 wall_ms=700 checksum=1000001
output rep=2 seed=9 ids=1,2 checksum=1000001"""


class DecodeTests(unittest.TestCase):
    def parse(self, text):
        return bench.parse_series(text, "dense", 16384, 2, 2, 1024, 2)

    def test_rank_only_eligible_wall_times(self):
        samples, ids = self.parse(series())
        self.assertEqual(ids, [9, 1, 2])
        for clocks, winner, count in [
            ([(1370, 6, .8, 95), (1369.99, 6, .8, 95)], 1, 1),
            ([(1398, 6, .8, 95), (1370, 6, .8, 95)], 2, 2),
            ([None, (1200, 6, .8, 95)], None, 0),
        ]:
            with patch.object(bench.gpu_clock, "summarize", side_effect=clocks):
                best, eligible = bench.rank(samples, [])
                self.assertEqual(eligible, count)
                self.assertEqual(None if best is None else best[0]["rep"], winner)

    def test_driver_times_only_complete_calls_after_idle_checks(self):
        prompt = b"9," * 16383 + b"9\n"
        out = io.StringIO()

        def launch(cmd, **kwargs):
            self.assertEqual(cmd[5].read_bytes(), prompt)
            self.assertEqual(cmd[6:-1], ["dense", "2", "2", "1024", "2"])
            for _ in range(2):
                runpy.run_path(str(cmd[-1]))
            return subprocess.CompletedProcess(cmd, 0, stdout=series())

        with tempfile.TemporaryDirectory() as directory:
            model = Path(directory) / "model.gguf"
            model.write_bytes(b"fixture")
            ids = Path(directory) / "ids"
            ids.write_bytes(prompt.replace(b"9,", b"09, ", 1))
            argv = ["bench", "--ids-file", str(ids), "--model", str(model), "--mode", "dense",
                    "--steps", "2", "--reps", "2", "--rest-seconds", "6"]
            with patch.object(sys, "argv", argv), patch.object(sys, "path", sys.path.copy()), \
                    patch("time.sleep") as sleep, patch("bench_prefill.gpu_utilization", return_value=9), \
                    patch.object(bench.gpu_clock, "observe", return_value=contextlib.nullcontext([])), \
                    patch.object(bench.gpu_clock, "summarize", side_effect=[(1370, 6, .9, 98), None]), \
                    patch.object(bench.subprocess, "run", side_effect=launch), \
                    contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
                bench.main()
        self.assertEqual(sleep.call_args_list, [call(1), call(1)] + [call(6), call(1), call(1)] * 2)
        self.assertIn("model_sha256=" + hashlib.sha256(b"fixture").hexdigest(), out.getvalue())
        self.assertIn("prompt_sha256=" + hashlib.sha256(prompt).hexdigest(), out.getvalue())
        self.assertIn("seed_and_output_sha256=" + hashlib.sha256(b"9,1,2").hexdigest(), out.getvalue())
        self.assertIn("best rep=1 tok_per_sec=2.500", out.getvalue())
        self.assertIn("eligible=1/2", out.getvalue())

    def test_reject_wrong_work_output_and_measurement(self):
        data = series()
        for old, new in [
            ("seed=9", "seed=3"), ("phase=dense", "phase=p8"),
            ("size=16384", "size=16383"), ("rep=1", "rep=2"), ("calls=2", "calls=1"),
            ("ids=1,2", "ids=2,1"), ("ids=1,2", "ids=1"), ("ids=1,2", "ids=1,131072"),
            ("checksum=1000001", "checksum=42"), ("protect=2", "protect=1"),
            ("wall_ms=800", "wall_ms=nan"), ("wall_ms=800", "wall_ms=801"),
            ("start_ms=2200 end_ms=2900", "start_ms=1700 end_ms=2400"),
            ("rows=1", "rows=1 rows=1"), ("sample ", "invalid "), ("output ", "extra "),
        ]:
            with self.subTest(old=old, new=new), self.assertRaises(ValueError):
                self.parse(data.replace(old, new, 1))
        for text in (data + "\n" + data, data.rsplit("\n", 1)[0], ""):
            with self.assertRaises(ValueError):
                self.parse(text)

    def test_do_not_rank_work_past_eos(self):
        for text in (series().replace("seed=9", "seed=11"),
                     series().replace("ids=1,2", "ids=2,1").replace("1000001", "2000007")):
            with self.assertRaisesRegex(ValueError, "EOS"):
                self.parse(text)

    def test_reject_changed_continuation_with_a_valid_checksum(self):
        lines = series().splitlines()
        lines[-2] = lines[-2].replace("1000001", "1000000")
        lines[-1] = "output rep=2 seed=9 ids=1,3 checksum=1000000"
        with self.assertRaisesRegex(ValueError, "Changed or incomplete"):
            self.parse("\n".join(lines))

    def test_require_the_recorded_gpu_cache_plan(self):
        plan = ("p8_metal=true refined=true gpu_pack=true cold_rows=15360 freeze_ms=310.5 "
                "allocated_kv_bytes=419243008 dense_kv_bytes=604053504 fp16_slots=6,7 "
                "compact_slots=2,3,4,5,8\n")
        trace = series().replace("phase=dense", "phase=p8")

        def parse(text):
            return bench.parse_series(text, "p8", 16384, 2, 2, 1024, 2)

        self.assertEqual(parse(plan + trace)[1], [9, 1, 2])
        # A cutoff counts only packed rows. At equality every converted
        # slot must actually be wide, with the corresponding byte count.
        def trial(data, cutoff):
            return bench.parse_series(data + trace, "p8", 16384, 2, 2, 1024, 2,
                                      wide_from_cold_rows=cutoff)

        below = plan.replace("p8_metal=true", "p8_metal=true wide_from_cold_rows=15361")
        at = below.replace("15361", "15360")
        wide = at.replace("2,3,4,5,8", "").replace("419243008", "438903808")
        self.assertEqual(trial(below, 15361)[1], [9, 1, 2])
        self.assertEqual(trial(wide, 15360)[1], [9, 1, 2])
        for bad in (plan, below, at, wide.replace("438903808", "419243008")):
            with self.assertRaises(ValueError):
                trial(bad, 15360)
        with self.assertRaises(ValueError):
            self.parse(plan + series())
        for bad in ["", plan + plan, plan.replace("true", "false"), plan.replace("15360", "0"),
                    plan.replace("6,7", "6,6"), plan.replace("6,7", "6,8"), plan.replace("6,7", "9,7"),
                    plan.replace("6,7", "6"), plan.replace("310.5", "nan"), plan.replace("419243008", "1"),
                    plan.replace("604053504", "2"), plan.replace("2,3,4,5,8", "2,3,4,5")]:
            with self.subTest(plan=bad), self.assertRaises(ValueError):
                parse(bad + trace)
