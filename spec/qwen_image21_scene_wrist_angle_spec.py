"""Numeric checks for the offline wrist angle proxy."""

import unittest

import numpy as np

from qwen_image21_scene_wrist_angle import estimate, fit_angle


def analytic_edges(rotation=0):
    y, x = np.mgrid[:256, :256]
    theta = np.arctan2(y - 124, x - 120) - np.deg2rad(rotation)
    radius = np.hypot(y - 124, x - 120)
    return (
        3 + np.cos(5 * theta + radius / 13) + 0.6 * np.sin(9 * theta - radius / 17)
    ).astype(np.float32)


class WristAngleSpec(unittest.TestCase):
    def test_known_rotations(self):
        reference = analytic_edges()
        for rotation in (-30, 0, 30):
            with self.subTest(rotation=rotation):
                fit = fit_angle(
                    reference,
                    analytic_edges(rotation),
                    np.arange(-60, 31, 3),
                    np.arange(58, 99, 4),
                    (0, 0),
                )
                self.assertEqual(fit["clockwise_deg"], rotation)
                self.assertGreater(fit["correlation"], 0.99)

    def test_missing_edges_rejected(self):
        blank = np.zeros((256, 256, 3), dtype=np.uint8)
        result = estimate(blank, blank)
        self.assertIsNone(result["relative_up_deg"])
        self.assertTrue(result["rejection_reasons"])

    def test_wrong_size(self):
        with self.assertRaises(ValueError):
            estimate(np.zeros((8, 8, 3)), np.zeros((8, 8, 3)))


if __name__ == "__main__":
    unittest.main()
