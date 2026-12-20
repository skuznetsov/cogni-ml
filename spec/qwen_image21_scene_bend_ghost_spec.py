"""Synthetic sensitivity and null checks for source-hand residual metrics."""

import json
import unittest

import numpy as np
from scipy import ndimage as ndi

from qwen_image21_scene_bend_depth import GRID
from qwen_image21_scene_bend_ghost import ghost


class GhostSpec(unittest.TestCase):
    def setUp(self):
        y, x = np.indices((192, 192))
        self.mask = (x - 90) ** 2 + (y - 90) ** 2 <= 8**2
        self.rig = {"palm": [90, 90], "elbow": [70, 90]}
        self.clean = np.full((192, 192, 3), 180, dtype=np.uint8)
        self.rest = self.clean.copy()
        fingers = self.mask & ((x % 4) < 2)
        self.rest[fingers] = 40
        self.field = GRID.astype(np.float32).copy()
        self.field[self.mask] = [10, 10]

    def measure(self, bent, field=None):
        return ghost(
            self.rest,
            bent,
            self.rig,
            90,
            self.field if field is None else field,
            self.mask,
        )

    def test_retained_fingers_and_clean_background(self):
        retained = self.measure(self.rest)
        clean = self.measure(self.clean)
        self.assertAlmostEqual(retained["dark_retention"], 1)
        self.assertAlmostEqual(retained["detail_retention"], 1)
        self.assertAlmostEqual(clean["dark_retention"], 0)
        self.assertAlmostEqual(clean["detail_retention"], 0)
        self.assertGreater(retained["blur_retention"], 0)
        self.assertLess(retained["blur_retention"], 0.8)
        json.dumps(clean, allow_nan=False)

    def test_blur_is_distinguishable_from_retained_detail(self):
        blurred = ndi.gaussian_filter(self.rest.astype(float), (2, 2, 0))
        result = self.measure(blurred)
        self.assertLess(result["detail_retention"], 0.8)
        self.assertGreater(result["dark_retention"], 0)

    def test_identity_excludes_nonvacated_hand(self):
        result = self.measure(self.rest, GRID)
        self.assertEqual(result["pixels"], 0)
        self.assertIsNone(result["dark_retention"])

    def test_new_foreground_excluded_and_ring_smear_detected(self):
        field = self.field.copy()
        field[90, 90] = [90, 90]
        self.assertLess(
            self.measure(self.rest, field)["pixels"], self.measure(self.rest)["pixels"]
        )
        smeared = self.clean.copy()
        ring = ndi.binary_dilation(self.mask, iterations=4) & ~self.mask
        smeared[ring] = 80
        self.assertGreater(self.measure(smeared)["smear_dark"], 0)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            self.measure(self.clean[:-1])
        field = self.field.copy()
        field[0, 0] = np.nan
        with self.assertRaises(ValueError):
            self.measure(self.clean, field)

    def test_wide_rejects_a_missed_thumb_outside_the_tip_window(self):
        rest = self.rest.copy()
        rest[69:91, 89:92] = 32
        bent = self.clean.copy()
        bent[69:72, 89:92] = 32
        g = ghost(rest, bent, self.rig, 90, self.field, self.mask)
        self.assertEqual(g["wide_largest"], 9)
        self.assertEqual(g["distal_retained_pixels"], 0)

    def test_stationary_distal_tip_and_smears(self):
        y, x = np.indices((192, 192))
        tip = (x >= 100) & (x <= 105) & (np.abs(y - 90) <= 2)
        mask = self.mask | tip
        rest = self.clean.copy()
        rest[mask] = 40
        field = self.field.copy()
        rig = {"elbow": [70, 90], "palm": [90, 90]}
        retained = ghost(rest, rest, rig, 90, field, mask)
        removed = ghost(rest, self.clean, rig, 90, field, mask)
        self.assertGreater(retained["distal_stationary"], 0)
        self.assertGreater(retained["distal_retained_pixels"], 0)
        self.assertEqual(removed["distal_retained_pixels"], 0)
        self.assertAlmostEqual(retained["distal_dark_retention"], 1)
        self.assertAlmostEqual(removed["distal_dark_retention"], 0)
        smear = self.clean.copy()
        smear[102, 104] = 255
        smear[101, 104] = 0
        changed = ghost(rest, smear, rig, 90, field, mask)
        self.assertGreater(changed["distal_bright_smear"], 0)
        self.assertGreater(changed["distal_dark_smear"], 0)
        self.assertGreater(changed["distal_rgb_smear"], 0)


if __name__ == "__main__":
    unittest.main()
