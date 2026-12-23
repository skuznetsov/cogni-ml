"""Check split-report pairing, direction, and strict sign changes."""

import unittest

from scene_pivot_comparison import ARMS, BRANCHES, MODELS, VIEWS
from scene_pivot_split_report import CONDITIONS, make_rows, render


def fixture():
    sites = {"attn": 21, "ffn": 17}
    return {
        condition: {
            model: (
                sites.copy(),
                {
                    (arm, branch, pair, view): (
                        (0.1, -0.2, -0.1, 0.2)
                        if condition == "support"
                        else (0.0, 0.2, 0.1, 0.0)
                    )
                    for arm in ARMS
                    for branch in BRANCHES
                    for pair in range(16, 24)
                    for view in VIEWS
                },
            )
            for model in MODELS
        }
        for condition in CONDITIONS
    }


class SplitReportSpec(unittest.TestCase):
    def test_pairing_and_strict_flips(self):
        rows = make_rows(fixture())
        self.assertEqual(len(rows), 128)
        near = next(r for r in rows if r["view"] == "near")
        self.assertAlmostEqual(near["support_immediate_aligned"], 0.3)
        self.assertEqual(near["support_immediate_flip"], 1)
        self.assertEqual(near["baseline_immediate_flip"], 0)
        self.assertEqual(near["baseline_final_flip"], 0)
        self.assertEqual(near["support_final_flip"], 1)
        self.assertEqual(near["split"], "selection")
        self.assertEqual(rows[-1]["split"], "held")
        self.assertIn('href="comparison.csv"', render(rows))

    def test_mismatched_sites_rejected(self):
        data = fixture()
        data["context"]["qwen"][0]["attn"] = 20
        with self.assertRaises(ValueError):
            make_rows(data)


if __name__ == "__main__":
    unittest.main()
