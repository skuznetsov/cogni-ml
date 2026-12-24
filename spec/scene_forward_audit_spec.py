"""Synthetic checks for the saved forward posterior audit."""

import copy
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from scene_forward_audit import audit_joint, file_digest, verify_archive


def synthetic_joint():
    cases, fold_cases, predictions = {}, {}, {}
    mass = np.zeros((3, 21, 73), dtype=np.float64)
    drift, pull = [-2, 0, 4], [3, 0, 4]
    for waist, (d, p) in enumerate(zip(drift, pull)):
        mass[waist, (d + 20) // 2, p + 36] = 1.0
    for i in range(48):
        key = f"case-{i:02d}"
        cases[key] = {
            "split": "test",
            "condition": "both",
            "cut": "wrap",
            "truth": [0, -1, 2],
            "drift": drift,
        }
        fold_cases[key] = {"mass": mass.tolist(), "drift": drift}
        predictions[key] = {"values": pull, "best": 1, "pred": 1}
    result = {
        "models": {
            "qwen": {"forward": {"predictions": {"9017": predictions, "clean": predictions}}}
        },
        "diagnostics": {
            "qwen": {
                "folds": {
                    "9017": {"cases": copy.deepcopy(fold_cases)},
                    "clean": {"cases": copy.deepcopy(fold_cases)},
                }
            }
        },
    }
    return result, cases


class ForwardAuditSpec(unittest.TestCase):
    def test_recomputes_joint_means_spread_sign_and_drift_error(self):
        result, cases = synthetic_joint()
        checked = audit_joint(result, cases, [9017])
        self.assertEqual(checked["joint_probability"]["qwen"]["posterior_distributions"], 288)
        self.assertEqual(checked["joint_probability"]["qwen"]["max_abs_sum_error"], 0)
        noisy = checked["posterior"]["qwen"]["noisy"]
        self.assertEqual(noisy["mean_posterior_std"], {"drift": 0, "pull": 0})
        self.assertEqual(noisy["posterior_correct_sign"], 1)
        self.assertEqual(noisy["posterior_correct_sign_n"], 96)
        self.assertEqual(noisy["drift_mae"], 0)
        self.assertEqual(noisy["near_zero_forced"], 48)
        self.assertEqual(checked["free_correct_seed_histogram"]["qwen"]["forward"], [0, 48])
        self.assertIsNone(noisy["mean_within_waist_correlation"])

    def test_joint_ambiguity_at_a_fixed_endpoint(self):
        result, cases = synthetic_joint()
        item = result["diagnostics"]["qwen"]["folds"]["9017"]["cases"]["case-00"]
        mass = np.zeros((21, 73))
        mass[9, 38] = mass[11, 34] = 0.5
        item["mass"][1] = mass.tolist()
        stats = audit_joint(result, cases, [9017])["posterior"]["qwen"]["noisy"]
        self.assertEqual(stats["correlation_n"], 1)
        self.assertAlmostEqual(stats["mean_within_waist_correlation"], -1.0)

    def test_rejects_perturbed_saved_drift_or_forward_mean(self):
        result, cases = synthetic_joint()
        result["diagnostics"]["qwen"]["folds"]["9017"]["cases"]["case-00"]["drift"][0] += 1
        with self.assertRaisesRegex(ValueError, "posterior drift mean"):
            audit_joint(result, cases, [9017])

        result, cases = synthetic_joint()
        result["models"]["qwen"]["forward"]["predictions"]["9017"]["case-00"]["values"][0] += 1
        with self.assertRaisesRegex(ValueError, "posterior pull mean"):
            audit_joint(result, cases, [9017])

    def test_rejects_invalid_joint_probability(self):
        result, cases = synthetic_joint()
        mass = result["diagnostics"]["qwen"]["folds"]["9017"]["cases"]["case-00"]["mass"]
        mass[0][0][0] = -0.1
        with self.assertRaisesRegex(ValueError, "negative joint probability"):
            audit_joint(result, cases, [9017])

        result, cases = synthetic_joint()
        mass = result["diagnostics"]["qwen"]["folds"]["9017"]["cases"]["case-00"]["mass"]
        mass[0][9][39] = 0.9
        with self.assertRaisesRegex(ValueError, "must sum to one"):
            audit_joint(result, cases, [9017])

    def test_requires_archived_v71_methods_to_match_exactly(self):
        reference = {
            "seeds": [9017, 35161, 52489],
            "sigma": 0.35,
            "levels": list(range(-20, 21, 4)),
            "methods": ["anchored", "upper", "multi", "offset"],
            "models": {
                "qwen": {
                    method: {"predictions": {"9017": {"case": {"values": [1, 2, 3]}}}}
                    for method in ("anchored", "upper", "multi", "offset")
                }
            },
            "diagnostics": {"qwen": {"folds": {}}},
            "sources": {},
            "baseline": "baseline-hash",
        }
        archived = copy.deepcopy(
            {key: value for key, value in reference.items() if key != "levels"}
        )
        archived["axes"] = {"drift": list(range(-20, 21, 2)), "pull": list(range(-36, 37))}
        archived["methods"] = [
            "forward",
            "inverse",
            "plain",
            "uncrossed",
            "endpoint",
            "anchored",
            "offset",
            "upper",
            "multi",
        ]
        with tempfile.TemporaryDirectory() as folder:
            forward_dir = Path(folder) / "forward"
            forward_dir.mkdir()
            design = forward_dir / "design.json"
            design.write_text("{}\n")
            reference_path = Path(folder) / "v71-results.json"
            reference_path.write_text(json.dumps(reference) + "\n")
            archived["crossed"] = file_digest(design)
            archived["baseline"] = file_digest(reference_path)
            verify_archive(archived, reference, forward_dir, reference_path)
            archived["models"]["qwen"]["multi"]["predictions"]["9017"]["case"]["values"][0] = 9
            with self.assertRaisesRegex(ValueError, "archived baseline differs"):
                verify_archive(archived, reference, forward_dir, reference_path)
            archived["crossed"] = "wrong"
            with self.assertRaisesRegex(ValueError, "crossed design digest"):
                verify_archive(archived, reference, forward_dir, reference_path)


if __name__ == "__main__":
    unittest.main()
