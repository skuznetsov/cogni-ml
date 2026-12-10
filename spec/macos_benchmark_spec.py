import copy
import importlib.util
from pathlib import Path
import unittest


spec = importlib.util.spec_from_file_location(
    "macos_benchmark", Path(__file__).resolve().parents[1] / "scripts/macos_benchmark.py"
)
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)


class ComparisonTest(unittest.TestCase):
    def setUp(self):
        self.baseline = {
            "contract": {"schema": 1, "revision": "abc", "models": {"backbone": "123"}},
            "cases": {
                "code-greedy": {
                    "inputs": 1536,
                    "prefix": 0,
                    "outputs": 128,
                    "prompt_sha256": "prompt",
                    "output_sha256": "output",
                    "metrics": {"tg_tps": {"median": 50.0}},
                }
            },
        }
        self.candidate = copy.deepcopy(self.baseline)
        self.candidate["cases"]["code-greedy"]["metrics"]["tg_tps"]["median"] = 60.0

    def test_matched_workload_gets_ratio(self):
        self.assertEqual(
            bench.compare_reports(self.baseline, self.candidate),
            [("code-greedy", "tg_tps", 50.0, 60.0, 1.2)],
        )

    def test_different_weights_or_engine_revision_reject_comparison(self):
        for field in ("models", "revision"):
            with self.subTest(field=field):
                candidate = copy.deepcopy(self.candidate)
                candidate["contract"][field] = "different"
                with self.assertRaisesRegex(ValueError, field):
                    bench.compare_reports(self.baseline, candidate)

    def test_different_tokens_reject_comparison(self):
        for field in ("prefix", "prompt_sha256", "output_sha256"):
            with self.subTest(field=field):
                candidate = copy.deepcopy(self.candidate)
                candidate["cases"]["code-greedy"][field] = "different"
                with self.assertRaisesRegex(ValueError, field):
                    bench.compare_reports(self.baseline, candidate)

    def test_matching_prefill_remains_comparable_when_decode_differs(self):
        for report in (self.baseline, self.candidate):
            report["cases"]["pp-2048"] = {
                "inputs": 2048, "prefix": 0, "outputs": 0,
                "prompt_sha256": "prefill", "output_sha256": None,
                "metrics": {"prefill_ms": {"median": 10.0}},
            }
        self.candidate["cases"]["code-greedy"]["output_sha256"] = "different"
        self.candidate["cases"]["pp-2048"]["metrics"]["prefill_ms"]["median"] = 5.0
        self.assertEqual(
            bench.compare_reports(self.baseline, self.candidate, ["pp-2048"]),
            [("pp-2048", "prefill_ms", 10.0, 5.0, 2.0)],
        )


if __name__ == "__main__":
    unittest.main()
