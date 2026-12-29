"""Negative controls for the Six diagnostic pairing and launch contract."""

from contextlib import redirect_stdout
from io import StringIO
from unittest import TestCase
from unittest.mock import patch

import bench_g32_six_probes as probes


class SixReplayTests(TestCase):
    def setUp(self):
        self.digests = {name: f"{i:064x}" for i, name in enumerate(("base", *probes.PROBES))}
        for left, right in probes.PAIRS:
            self.digests[right] = self.digests[left]

    def test_mismatched_inert_or_missing_interventions_are_rejected(self):
        probes.check_outputs(self.digests)
        for name in self.digests:
            with self.subTest(name=name), self.assertRaises(ValueError):
                probes.check_outputs({k: v for k, v in self.digests.items() if k != name})
        for _, right in probes.PAIRS:
            with self.subTest(probe=right), self.assertRaisesRegex(ValueError, "Different"):
                probes.check_outputs({**self.digests, right: "a" * 64})
        with self.assertRaisesRegex(ValueError, "Indistinguishable"):
            probes.check_outputs({**self.digests, "cheap": self.digests["real"]})

    def test_sweeps_are_isolated_and_checked_before_ranking(self):
        names = list(probes.PROBES)
        sources = {shader: shader for shader, _ in probes.PROBES.values()}
        for damaged in (None, "output", "clock"):
            pending = ["base", *names, *reversed(names)]

            def collect(command, mode, arm, *, diagnostic=None):
                key = pending.pop(0)
                self.assertEqual(mode, "six")
                digest = self.digests[key]
                if key == "base":
                    self.assertEqual((command[4], arm, diagnostic), ("six", "base", None))
                    return [], [], f"validated {digest}"
                self.assertEqual((command[4], arm), ("six-probe", "candidate"))
                self.assertEqual((command[6], diagnostic), probes.PROBES[key])
                self.assertEqual(command[-1], diagnostic)
                if damaged == "output" and not pending:
                    digest = "b" * 64
                return [key], [], f"diagnostic {diagnostic} {digest}"

            def rank(rows, samples, arm, mode):
                self.assertFalse(pending)
                self.assertEqual(arm, "candidate")
                if damaged == "clock" and rows == ["aliased"]:
                    return {}
                return {arm: (89., 1398., 100., .9, "round=2")}

            with patch.object(probes.bench, "collect", side_effect=collect), \
                 patch.object(probes.bench, "best_samples", side_effect=rank) as best, \
                 redirect_stdout(StringIO()) as output:
                if damaged == "output":
                    with self.assertRaisesRegex(ValueError, "Unstable"):
                        probes.replay("runner", sources, "weights", "captures")
                    best.assert_not_called()
                elif damaged == "clock":
                    with self.assertRaisesRegex(ValueError, "1370 MHz.*aliased"):
                        probes.replay("runner", sources, "weights", "captures")
                    self.assertEqual(output.getvalue(), "")
                else:
                    probes.replay("runner", sources, "weights", "captures")
                    self.assertEqual(best.call_count, 2 * len(names))
                    self.assertEqual(len(output.getvalue().splitlines()), 2 * len(names))
