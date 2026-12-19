"""CPU-only tests for source independence and target responsiveness metrics."""
import importlib.util
from pathlib import Path
import unittest

import numpy as np


SOURCE = Path(__file__).resolve().parents[1] / "scripts/qwen_image21_yale_consistency.py"
SPEC = importlib.util.spec_from_file_location("yale_consistency", SOURCE)
diagnostic = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(diagnostic)


class YaleConsistencySpec(unittest.TestCase):
    def setUp(self):
        self.target = np.array([[[0., 1.], [2., 3.], [4., 5.]],
                                [[3., 4.], [5., 6.], [7., 8.]]])

    def test_perfect(self):
        pred = np.repeat(self.target[:, :, None, :], 4, axis=2)
        result = diagnostic.metrics(pred, self.target)
        self.assertEqual(result["source_dispersion_rmse"], 0)
        self.assertEqual(result["target_rmse"], 0)
        self.assertEqual(result["response_error_over_signal"], 0)
        self.assertAlmostEqual(result["response_gain"], 1)

    def test_constant_person_mean_cannot_pass_response(self):
        pred = np.repeat(self.target.mean(axis=1, keepdims=True), 3, axis=1)
        pred = np.repeat(pred[:, :, None, :], 4, axis=2)
        result = diagnostic.metrics(pred, self.target)
        self.assertEqual(result["source_dispersion_rmse"], 0)
        self.assertAlmostEqual(result["response_error_over_signal"], 1)
        self.assertAlmostEqual(result["response_gain"], 0)
        self.assertAlmostEqual(result["target_error_over_signal"], 1)

    def test_identity_is_source_dependent_and_unresponsive(self):
        source = np.array([[[0., 1.], [4., 5.]], [[3., 4.], [7., 8.]]])
        pred = np.repeat(source[:, None, :, :], 3, axis=1)
        result = diagnostic.metrics(pred, self.target)
        self.assertGreater(result["source_dispersion_rmse"], 0)
        self.assertAlmostEqual(result["response_error_over_signal"], 1)
        self.assertAlmostEqual(result["response_gain"], 0)

    def test_source_variation_with_correct_mean(self):
        pred = self.target[:, :, None, :] + np.array([-1., 1.])[None, None, :, None]
        result = diagnostic.metrics(pred, self.target)
        self.assertAlmostEqual(result["source_dispersion_rmse"], 1)
        self.assertAlmostEqual(result["target_rmse"], 1)
        self.assertAlmostEqual(result["response_error_over_signal"], 0)
        self.assertAlmostEqual(result["response_gain"], 1)

    def test_invalid_or_zero_signal(self):
        pred = np.zeros((1, 2, 2, 3))
        target = np.zeros((1, 2, 3))
        result = diagnostic.metrics(pred, target)
        self.assertIsNone(result["response_gain"])
        pred[0, 0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            diagnostic.metrics(pred, target)
        with self.assertRaises(ValueError):
            diagnostic.metrics(np.zeros((1, 2, 2, 3)), np.zeros((1, 3, 3)))

    def test_sources_are_distinct_and_exclude_targets(self):
        angles = [(a, 0) for a in range(20)]
        targets = angles[4:8]
        sources = diagnostic.source_angles(angles, targets)
        self.assertEqual(len(set(sources)), 6)
        self.assertFalse(set(sources) & set(targets))


if __name__ == "__main__":
    unittest.main()
