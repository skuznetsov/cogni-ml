"""Check the projection timing protocol without running Metal."""

from contextlib import nullcontext
import io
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
