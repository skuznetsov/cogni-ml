"""Specs for the independent neutral-pull recount."""

import unittest

from scene_neutral_audit import choose, count, paired


class NeutralAuditSpec(unittest.TestCase):
    def test_selection_uses_strict_threshold_and_first_minimum(self):
        self.assertEqual(choose([1.0, -1.0, 4.0], 1.0), (0, -1))
        self.assertEqual(choose([1.0, -1.0, 4.0], 1.01), (0, 0))

    def test_recounts_forced_accepts_and_false_controls(self):
        cases = {
            "partial": {"truth": [0, -1, 1], "signed": [0, 0, -6]},
            "complete": {"truth": [0, 1, 2], "signed": [0, 3, -5]},
        }
        predictions = {
            "9017": {
                "partial": {"best": 1, "pred": 1, "values": [1, -1, -2]},
                "complete": {"best": 0, "pred": 0, "values": [1, 3, -5]},
            }
        }
        result = count(cases, predictions, ["9017"], list(cases))
        self.assertEqual((result["forced"], result["accepted"], result["exact"]), (1, 2, 1))
        self.assertEqual((result["missed"], result["false"], result["complete"]), (0, 1, 1))
        self.assertEqual(result["far"], {"sign": 2, "n": 2})

    def test_paired_summary_counts_assignments_not_seed_rows(self):
        seeds = ["9017", "35161", "52489"]
        cases, models = {}, {
            "qwen": {"anchored": {"predictions": {}}, "stable": {"predictions": {}}}
        }
        for seed in seeds:
            models["qwen"]["anchored"]["predictions"][seed] = {}
            models["qwen"]["stable"]["predictions"][seed] = {}
        for i in range(36):
            key = f"case-{i}"
            cases[key] = {"split": "test", "condition": "both", "truth": [0, -1, 1]}
            for seed in seeds:
                models["qwen"]["anchored"]["predictions"][seed][key] = {
                    "best": 0,
                    "pred": 0,
                    "values": [0, 2, 3],
                }
                models["qwen"]["stable"]["predictions"][seed][key] = {
                    "best": 1,
                    "pred": 1,
                    "values": [4, 0, 5],
                }
        result = paired(cases, models, "qwen", ["anchored", "stable"], seeds)["stable"]
        self.assertEqual((result["assignments"], result["seeds_per_assignment"]), (36, 3))
        self.assertEqual((result["rank_improved"], result["forced_gains"]), (36, 36))
        self.assertEqual(result["correct_all_three_seeds"], 36)


if __name__ == "__main__":
    unittest.main()
