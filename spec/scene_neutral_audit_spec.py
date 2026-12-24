"""Specs for the independent neutral-pull recount."""

import unittest

from scene_neutral_audit import (
    audit_selections,
    choose,
    count,
    paired,
    raw_paired,
    selection_stats,
)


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

    def test_raw_noisy_pairs_count_direction_and_forced_choice_rows(self):
        seeds = ["9017", "35161", "52489"]
        cases = {
            "partial": {
                "truth": [0, -1, 1],
                "signed": [1, 0, -1],
                "split": "test",
                "condition": "both",
            },
            "complete": {
                "truth": [0, 1, 2],
                "signed": [2, -1, 1],
                "split": "test",
                "condition": "both",
            },
        }
        methods = {
            method: {"predictions": {seed: {} for seed in seeds}} for method in ("multi", "upper")
        }
        for seed in seeds:
            methods["multi"]["predictions"][seed] = {
                "partial": {"best": 1, "values": [2, 0.1, -3]},
                "complete": {"best": 1, "values": [1, -1, 1]},
            }
            methods["upper"]["predictions"][seed] = {
                "partial": {"best": 0, "values": [-2, 3, -3]},
                "complete": {"best": 1, "values": [1, 1, 1]},
            }

        result = raw_paired(cases, methods, [("multi", "upper")], seeds)["multi_vs_upper"]
        self.assertEqual(
            result["direction"],
            {
                "n": 15,
                "wins": 6,
                "losses": 0,
                "ties": 9,
                "left_correct": 15,
                "right_correct": 9,
            },
        )
        self.assertEqual(
            result["forced"],
            {
                "n": 3,
                "wins": 3,
                "losses": 0,
                "ties": 0,
                "left_correct": 3,
                "right_correct": 0,
            },
        )

    def test_selection_summary_uses_true_drift_and_counts_bank_winners(self):
        levels = [-1.0, 0.0, 1.0]
        cases = {
            "a": {"drift": [-1.0, 0.0, 1.0]},
            "b": {"drift": [1.0, -1.0, 0.0]},
        }
        selected = {"a": [-1.0, 1.0, 1.0], "b": [0.0, -1.0, 0.0]}
        result = selection_stats(levels, cases, ["a", "b"], selected)
        self.assertEqual(result["winner_histogram"], [2, 2, 2])
        self.assertAlmostEqual(result["natural_drape_mae_px"], 1 / 3)
        self.assertEqual(result["per_waist"][0]["winner_histogram"], {"-1": 1, "0": 1, "1": 0})
        self.assertEqual(result["per_waist"][0]["natural_drape_mae_px"], 0.5)
        self.assertEqual(result["per_waist"][1]["natural_drape_mae_px"], 0.5)

    def test_v71_requires_selection_diagnostics_for_every_fold(self):
        levels = list(range(-20, 21, 4))
        cases = {
            f"case-{i}": {"split": "test", "condition": "both", "drift": [0, 0, 0]}
            for i in range(48)
        }
        selection = {key: [0.0, 0.0, 0.0] for key in cases}
        score = {"histogram": [0, 0, 0, 0, 0, 144, 0, 0, 0, 0, 0], "drift_mae": 0.0}
        folds = {
            seed: {"selection": selection, "scores": {"multi": score}} for seed in ("9017", "clean")
        }
        result = {
            "levels": levels,
            "methods": ["multi"],
            "models": {"qwen": {"multi": {}}},
            "diagnostics": {"qwen": {"folds": folds}},
        }
        audited = audit_selections(result, cases, [9017])
        self.assertEqual(audited["qwen"]["selection"]["noisy"]["n"], 144)
        self.assertEqual(audited["qwen"]["selection"]["noisy"]["natural_drape_mae_px"], 0)

        del folds["clean"]["selection"]
        with self.assertRaises(ValueError):
            audit_selections(result, cases, [9017])


if __name__ == "__main__":
    unittest.main()
