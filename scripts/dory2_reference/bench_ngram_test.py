"""Check benchmark parsing and clock-based selection without Metal."""

import argparse
import contextlib
import io
import unittest
from unittest.mock import patch

import bench_ngram as bench


def output(warmup=1, repeat=2, drafter="ngram"):
    lines = []
    start = 1_000_000_000
    for index in range(-warmup, repeat):
        modes = ("serial", drafter) if index % 2 == 0 else (drafter, "serial")
        for mode in modes:
            end = start + 1_000_000_000
            counts = "blocks=0 proposed=0 accepted=0 rollbacks=0" if mode in ("serial", "queued") else (
                "blocks=3 proposed=8 accepted=5 rollbacks=2")
            lines.append(f"{'warmup' if index < 0 else 'sample'} mode={mode} index={index} "
                         f"generated_tokens=9 decode_steps=8 decode_ms=1000 "
                         f"start_ns={start} end_ns={end} position=12 {counts}")
            start = end + 1_000_000
    return "\n".join(lines)


class BenchmarkTest(unittest.TestCase):
    args = argparse.Namespace(warmup=1, repeat=2, tokens=12, drafter="ngram", max_rows=8)

    def test_first_pass_reports_inactive_drafts(self):
        args = argparse.Namespace(warmup=1, repeat=2, tokens=12, drafter="first-pass", max_rows=8)
        source = output(drafter="first-pass")
        samples = bench.samples_from_output(source, args, 4)
        self.assertEqual(samples["first-pass"][0][-1], (3, 8, 5, 2))
        zero = source.replace("blocks=3 proposed=8 accepted=5 rollbacks=2",
                              "blocks=0 proposed=0 accepted=0 rollbacks=0")
        samples = bench.samples_from_output(zero, args, 4)
        with contextlib.redirect_stderr(io.StringIO()) as stderr:
            bench.warn_inactive(samples, args)
        self.assertIn("no nonempty draft", stderr.getvalue())

    def test_one_row_cannot_report_drafts(self):
        args = argparse.Namespace(warmup=1, repeat=2, tokens=12, drafter="first-pass", max_rows=1)
        with self.assertRaisesRegex(ValueError, "Invalid first-pass counts"):
            bench.samples_from_output(output(drafter="first-pass"), args, 4)
        source = output(drafter="first-pass").replace(
            "blocks=3 proposed=8 accepted=5 rollbacks=2", "blocks=0 proposed=0 accepted=0 rollbacks=0")
        samples = bench.samples_from_output(source, args, 4)
        with contextlib.redirect_stderr(io.StringIO()) as stderr:
            bench.warn_inactive(samples, args)
        self.assertEqual(stderr.getvalue(), "")

    def test_invalid_drafter_options_fail_before_gpu_preflight(self):
        for options in (["--fixed-window"], ["--ctx", "262145"], ["--tokens", "262145"],
                        ["--drafter", "first-pass", "--loops", "1"],
                        ["--drafter", "queued", "--fixed-window"],
                        ["--drafter", "first-pass", "--max-rows", "9"]):
            with self.subTest(options=options), patch.object(bench.sys, "argv", ["bench", "model", "--ids", "1", *options]):
                with patch.object(bench, "gpu_preflight") as preflight, contextlib.redirect_stderr(io.StringIO()):
                    with self.assertRaises(SystemExit) as error:
                        bench.main()
                self.assertEqual(error.exception.code, 2)
                preflight.assert_not_called()

    def test_large_context_keeps_prompt_file_out_of_argv(self):
        argv = ["bench", "model", "--ids-file", "prompt.ids", "--ctx", "262144"]
        with patch.object(bench.sys, "argv", argv), patch.object(bench, "gpu_preflight"), \
                patch.object(bench, "read_ids", return_value=["42"] * 65536), \
                patch.object(bench.gpu_clock, "observe"), patch.object(bench.subprocess, "run") as run, \
                patch.object(bench.gpu_clock, "summarize", return_value=(1398, 8, .9, 99.9)), \
                contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
            run.return_value.returncode = 0
            run.return_value.stdout = output(repeat=3).replace("position=12 ", "position=65544 ")
            bench.main()
        command = run.call_args.args[0]
        self.assertNotIn("--ids", command)
        self.assertEqual(str(command[command.index("--ids-file") + 1]), "prompt.ids")
        self.assertEqual(command[command.index("--ctx") + 1], "262144")

    def test_rest_budget_and_native_option(self):
        # Four pairs including warmup would spend the entire timeout resting.
        for ms in ("-1", "37500"):
            argv = ["bench", "model", "--ids", "1", "--rest-ms", ms]
            with self.subTest(ms=ms), patch.object(bench.sys, "argv", argv):
                with patch.object(bench, "gpu_preflight") as preflight, contextlib.redirect_stderr(io.StringIO()):
                    with self.assertRaises(SystemExit) as error:
                        bench.main()
                self.assertEqual(error.exception.code, 2)
                preflight.assert_not_called()
        argv = ["bench", "model", "--ids", "1,2,3,4", "--rest-ms", "5000"]
        with patch.object(bench.sys, "argv", argv), patch.object(bench, "gpu_preflight"), \
                patch.object(bench.gpu_clock, "observe"), patch.object(bench.subprocess, "run") as run, \
                patch.object(bench.gpu_clock, "summarize", return_value=(1398, 8, .9, 99.9)), \
                contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
            run.return_value.returncode = 0
            run.return_value.stdout = output(repeat=3)
            bench.main()
        command = run.call_args.args[0]
        self.assertEqual(command[command.index("--rest-ms") + 1], "5000")

    def test_alternating_order_including_warmup(self):
        samples = bench.samples_from_output(output(), self.args, 4)
        self.assertEqual([row[0] for row in samples["serial"]], [0, 1])
        self.assertEqual([row[0] for row in samples["ngram"]], [0, 1])
        self.assertEqual(samples["ngram"][0][-1], (3, 8, 5, 2))

    def test_reject_incomplete_or_inconsistent_output(self):
        source = output()
        for altered in [
                source.rsplit("\n", 1)[0],
                "\n".join(source.splitlines()[2:]),
                source.replace("mode=ngram", "mode=serial", 1),
                source.replace("decode_steps=8", "decode_steps=7", 1),
                source.replace("position=12", "position=13", 1),
                source.replace("decode_ms=1000", "decode_ms=999", 1),
                source.replace("start_ns=1000000000", "start_ns=0", 1),
                source.replace("accepted=5", "accepted=11", 1),
                source.replace("rollbacks=2", "rollbacks=0", 1),
                source.replace("blocks=3", "blocks=4", 1),
                source.replace("blocks=0", "blocks=1", 1)]:
            with self.subTest(altered=altered[:100]), self.assertRaises(ValueError):
                bench.samples_from_output(altered, self.args, 4)

    def test_select_best_only_after_clock_filtering(self):
        def row(index, ms):
            return (index, ms, 100, 1_000_000_000, 2_000_000_000, (0, 0, 0, 0))

        samples = {"serial": [row(0, 100), row(1, 120), row(2, 130)],
                   "ngram": [row(0, 80), row(1, 90), row(2, 100)]}
        clocks = [(1369.9, 8, .9, 96.0), (1370, 8, .9, 96.0), (1398, 8, .9, 96.0),
                  None, (1398, 8, .9, 96.0), (1398, 8, .9, 96.0)]
        with patch.object(bench.gpu_clock, "summarize", side_effect=clocks):
            with contextlib.redirect_stderr(io.StringIO()):
                best = bench.best_samples(samples, [])
        self.assertEqual(best["serial"][0][0], 1)
        self.assertEqual(best["ngram"][0][0], 1)

    def test_refuse_comparison_without_both_modes_at_floor(self):
        samples = {"serial": [(0, 100, 8, 1, 2, (0, 0, 0, 0))],
                   "ngram": [(0, 80, 8, 3, 4, (1, 1, 1, 0))]}
        with patch.object(bench.gpu_clock, "summarize", side_effect=[(1370, 3, .8, 96.0), None]):
            with contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaisesRegex(ValueError, "No ngram repetition"):
                    bench.best_samples(samples, [])

    def test_queued_counts_must_be_zero(self):
        args = argparse.Namespace(warmup=1, repeat=2, tokens=12, drafter="queued", max_rows=8)
        source = output(drafter="queued")
        samples = bench.samples_from_output(source, args, 4)
        self.assertEqual(samples["queued"][0][-1], (0, 0, 0, 0))
        lines = source.splitlines()
        queued_row = next(i for i, line in enumerate(lines) if "mode=queued" in line)
        lines[queued_row] = lines[queued_row].replace(
            "blocks=0 proposed=0 accepted=0 rollbacks=0", "blocks=1 proposed=1 accepted=1 rollbacks=0")
        with self.assertRaisesRegex(ValueError, "Invalid queued counts"):
            bench.samples_from_output("\n".join(lines), args, 4)

    def test_queued_uses_independent_fastest_eligible_repetitions(self):
        def row(index, ms):
            return (index, ms, 8, 1_000_000_000, 2_000_000_000, (0, 0, 0, 0))

        samples = {"serial": [row(0, 10), row(1, 5)], "queued": [row(0, 1), row(1, 8)]}
        high, low = (1370, 8, .9, 99.9), (1369.9, 8, .9, 99.9)
        with patch.object(bench.gpu_clock, "summarize", side_effect=[high, low, low, high]):
            with contextlib.redirect_stderr(io.StringIO()):
                best = bench.best_samples(samples, [])
        self.assertEqual(best["serial"][0][0], 0)
        self.assertEqual(best["queued"][0][0], 1)

    def test_queued_cli_and_label(self):
        argv = ["bench", "model", "--ids", "1,2,3,4", "--drafter", "queued"]
        with patch.object(bench.sys, "argv", argv), patch.object(bench, "gpu_preflight"), \
                patch.object(bench.gpu_clock, "observe"), patch.object(bench.subprocess, "run") as run, \
                patch.object(bench.gpu_clock, "summarize", return_value=(1398, 8, .9, 99.9)), \
                contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()) as stdout:
            run.return_value.returncode = 0
            run.return_value.stdout = output(repeat=3, drafter="queued")
            bench.main()
        command = run.call_args.args[0]
        self.assertEqual(command[command.index("--drafter") + 1], "queued")
        self.assertIn("best mode=queued index=", stdout.getvalue())
        self.assertIn("speedup=", stdout.getvalue())

    def test_ids_are_bounded_decimal(self):
        self.assertEqual(bench.parse_ids("0, 131071"), ["0", "131071"])
        for value in ["", "1,", "-1", "131072", "one", "١"]:
            with self.subTest(value=value), self.assertRaises(argparse.ArgumentTypeError):
                bench.parse_ids(value)


if __name__ == "__main__":
    unittest.main()
