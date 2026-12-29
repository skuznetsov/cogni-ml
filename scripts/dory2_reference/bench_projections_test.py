"""Check the projection timing protocol without running Metal."""

from contextlib import nullcontext
import io
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

import bench_projections as bench


def series():
    rows = []
    for i, key in enumerate(bench.order()):
        calls = 384 if i < 2 else 12288
        start = (i + 1) * 1_000_000_000
        rows.append(f"sample {key} calls={calls} gpu_ms={500+i} start_ns={start} end_ns={start+900_000_000}")
    return rows


class ProjectionTests(unittest.TestCase):
    def test_clock_floor_and_utilization_apply_before_selection(self):
        valid = (1370, 7, .8, 70)
        clocks = [(1369.99, 7, .9, 100), None, valid, (1398, 8, .9, 69.9), valid, valid]
        with patch.object(bench.gpu_clock, "summarize", side_effect=clocks) as summarize:
            best = bench.best_samples(series(), [])
        self.assertEqual(summarize.call_count, 6)
        self.assertTrue(all(c.kwargs == {"include_utilization": True} for c in summarize.call_args_list))
        self.assertAlmostEqual(best["base"][0], 504000 / 12288)
        self.assertAlmostEqual(best["candidate"][0], 506000 / 12288)

    def test_no_winner_when_clocks_are_missing(self):
        with patch.object(bench.gpu_clock, "summarize", return_value=None):
            self.assertEqual(bench.best_samples(series(), []), {})

    def test_malformed_or_unpaired_windows_fail_closed(self):
        rows = series()
        cases = [rows[:-1], rows + [rows[-1]], [rows[1], rows[0], *rows[2:]]]
        for old, new in (("calls=12288", "calls=384"), ("gpu_ms=507", "gpu_ms=nan"),
                         ("gpu_ms=507", "gpu_ms=910"), ("start_ns=8000000000", "start_ns=7000000000"),
                         ("arm=base", "arm=candidate"), ("end_ns=", "stop_ns=")):
            cases.append(rows[:-1] + [rows[-1].replace(old, new)])
        for case in cases:
            with self.subTest(last=case[-1]), self.assertRaises(ValueError):
                bench.best_samples(case, [])

    def test_cannot_rank_before_bit_validation(self):
        output = "".join(f"await_idle {key}\n{row}\n" for key, row in zip(bench.order(), series()))
        runner = Mock(stdout=io.StringIO(output), stdin=io.StringIO())
        with patch.object(bench, "gpu_preflight"), \
             patch.object(bench.gpu_clock, "observe", return_value=nullcontext([])), \
             patch.object(bench.subprocess, "Popen", return_value=nullcontext(runner)), \
             patch.object(bench, "best_samples") as rank:
            with self.assertRaisesRegex(ValueError, "validation"):
                bench.run([], "q6")
            rank.assert_not_called()


class IsolatedTests(unittest.TestCase):
    def test_separate_processes_require_equal_fp32_before_ranking(self):
        for candidate_digest in ("a" * 64, "b" * 64, "not-a-digest"):
            with self.subTest(candidate_digest=candidate_digest):
                def execute(command, **kwargs):
                    arm = command[-1]
                    rows = [r for r in series() if f"arm={arm}" in r]
                    output = "".join(f"await_idle {key}\n{row}\n"
                                     for key, row in zip(bench.order(arm), rows))
                    digest = "a" * 64 if arm == "base" else candidate_digest
                    runner = Mock(stdout=io.StringIO(output + f"validated {digest}\n"), stdin=io.StringIO())
                    runner.wait.return_value = 0
                    return nullcontext(runner)

                with patch.object(bench, "gpu_preflight") as guard, \
                     patch.object(bench.gpu_clock, "observe", side_effect=lambda: nullcontext([])), \
                     patch.object(bench.subprocess, "Popen", side_effect=execute) as launch, \
                     patch.object(bench.gpu_clock, "summarize", return_value=(1398, 8, .93, 100)) as clock:
                    if candidate_digest == "a" * 64:
                        best = bench.run(["runner"], "q6", isolated=True)
                        self.assertEqual(guard.call_count, 10)
                        self.assertEqual(clock.call_count, 6)
                        self.assertEqual(best["base"][-1], "round=1")
                        self.assertEqual(best["candidate"][-1], "round=1")
                    else:
                        with self.assertRaisesRegex(ValueError, "validation|FP32"):
                            bench.run(["runner"], "q6", isolated=True)
                        clock.assert_not_called()
                    self.assertEqual([c.args[0] for c in launch.call_args_list],
                                     [["runner", "base"], ["runner", "candidate"]])

    def test_diagnostic_footer_cannot_validate_an_inference_arm(self):
        arm = "candidate"
        prefix = "".join(f"await_idle {key}\nsample {key} fields\n" for key in bench.order(arm))
        for data, label, valid in ((None, "diagnostic original", False),
                                   ("identity", "diagnostic original", False),
                                   ("identity", "validated", False),
                                   ("identity", "diagnostic identity", True)):
            footer = label + " " + "a" * 64
            runner = Mock(stdout=io.StringIO(prefix + footer), stdin=io.StringIO())
            runner.wait.return_value = 0
            with self.subTest(data=data, label=label), patch.object(bench, "gpu_preflight"), \
                 patch.object(bench.gpu_clock, "observe", return_value=nullcontext([])), \
                 patch.object(bench.subprocess, "Popen", return_value=nullcontext(runner)):
                if valid:
                    self.assertEqual(bench.collect([], "six", arm, diagnostic=data)[2], footer)
                else:
                    with self.assertRaisesRegex(ValueError, "validation"):
                        bench.collect([], "six", arm, diagnostic=data)

    def test_reject_invalid_diagnostic_before_launch(self):
        with patch.object(bench, "gpu_preflight") as launch:
            for mode, arm, data in (("six", "base", "original"), ("q4", "candidate", "tiled"),
                                    ("six", None, "identity"), ("six", "candidate", ".*")):
                with self.assertRaisesRegex(ValueError, "configuration"):
                    bench.collect([], mode, arm, diagnostic=data)
            launch.assert_not_called()

    def test_stripe_launch_requires_captures_and_forces_isolation(self):
        paths = ["--stripe-data", ".", "."]
        for mode, data in (("stripe", []), ("six", []), ("q4", paths), ("stripe", paths), ("six", paths)):
            args = ["bench", __file__, mode, __file__, *data]
            with self.subTest(mode=mode, data=data), patch.object(bench.sys, "argv", args), \
                 patch.object(bench.sys, "stderr", io.StringIO()), \
                 patch.object(bench, "run", return_value={}) as run:
                if mode in ("stripe", "six") and data:
                    with self.assertRaisesRegex(SystemExit, "No eligible comparison"):
                        bench.main()
                    command, kind, isolated = run.call_args.args
                    self.assertEqual((kind, isolated), (mode, True))
                    self.assertEqual(command[-2:], [Path.cwd()] * 2)
                else:
                    with self.assertRaises(SystemExit) as failure:
                        bench.main()
                    self.assertEqual(failure.exception.code, 2)
                    run.assert_not_called()

    def test_reject_coverage_below_cutoff(self):
        with patch.object(bench.gpu_clock, "summarize", return_value=(1398, 7, .69999, 99)):
            self.assertEqual(bench.best_samples(series(), []), {})

    def test_stripe_uses_complete_l2_visit_rings(self):
        rows = [r.replace("calls=384", "calls=480").replace("calls=12288", "calls=12000")
                for r in series() if "arm=candidate" in r]
        with patch.object(bench.gpu_clock, "summarize", return_value=(1398, 7, .90, 99)):
            for mode in ("stripe", "six"):
                best = bench.best_samples(rows, [], "candidate", mode)
                self.assertAlmostEqual(best["candidate"][0], 502000 / 12000)
                with self.assertRaisesRegex(ValueError, "counts"):
                    bench.best_samples([rows[0].replace("calls=480", "calls=479"), *rows[1:]],
                                       [], "candidate", mode)
            with self.assertRaisesRegex(ValueError, "counts"):
                bench.best_samples(rows, [], "candidate", "q4")
