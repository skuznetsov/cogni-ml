"""Run with PYTHONPATH=scripts python3 spec/hy_box_track_spec.py."""

import unittest

import cv2
import numpy as np

from hy_box_panel import JOINTS, render
from hy_box_track import MARKERS, track


class BoxTrackSpec(unittest.TestCase):
    def test_panel_identity(self):
        for layout in range(4):
            for joint in JOINTS:
                with self.subTest(layout=layout, joint=joint):
                    image = render(layout, joint)
                    for dx, dy, quality in track(image, image).values():
                        self.assertLess(abs(dx) + abs(dy), 0.05)
                        self.assertGreater(quality, 0.99)

    def test_large_marker_translation(self):
        image = render(0, "chain")
        for dx in (-80, 64):
            moved = cv2.warpAffine(
                image,
                np.float32([[1, 0, dx], [0, 1, 0]]),
                (512, 512),
                borderMode=cv2.BORDER_REFLECT,
            )
            for name, (x, y, quality) in track(image, moved).items():
                if name == "camera":
                    continue
                self.assertAlmostEqual(x, dx, delta=0.1)
                self.assertAlmostEqual(y, 0, delta=0.1)
                self.assertGreater(quality, 0.99)

    def test_fractional_camera_translation(self):
        image = render(2, "rigid")
        moved = cv2.warpAffine(
            image,
            np.float32([[1, 0, 3.25], [0, 1, -2.5]]),
            (512, 512),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT,
        )
        for dx, dy, quality in track(image, moved).values():
            self.assertAlmostEqual(dx, 3.25, delta=0.3)
            self.assertAlmostEqual(dy, -2.5, delta=0.3)
            self.assertGreater(quality, 0.8)

    def test_independent_marker_motion_with_stationary_background(self):
        rng = np.random.default_rng(31)
        image = rng.integers(0, 256, (512, 512, 3), dtype=np.uint8)
        moved = image.copy()
        shifts = {"grip": -18, "a": -18, "b1": 20, "b2": 20}
        # Remove source patches before placing them at their new positions.
        for x, y in MARKERS.values():
            moved[y - 20 : y + 20, x - 20 : x + 20] = rng.integers(
                0, 256, (40, 40, 3), dtype=np.uint8
            )
        for name, (x, y) in MARKERS.items():
            dx = shifts[name]
            moved[y - 20 : y + 20, x + dx - 20 : x + dx + 20] = image[
                y - 20 : y + 20, x - 20 : x + 20
            ]
        result = track(image, moved)
        for name, dx in shifts.items():
            self.assertAlmostEqual(result[name][0], dx, delta=0.1)
            self.assertAlmostEqual(result[name][1], 0, delta=0.1)
            self.assertGreater(result[name][2], 0.99)
        self.assertLess(abs(result["camera"][0]) + abs(result["camera"][1]), 0.1)
        self.assertGreater(result["camera"][2], 0.99)

    def test_duplicate_and_flat_are_unusable(self):
        rng = np.random.default_rng(17)
        image = rng.integers(0, 256, (512, 512, 3), dtype=np.uint8)
        duplicate = image.copy()
        x, y = MARKERS["grip"]
        duplicate[y - 20 : y + 20, x + 48 - 20 : x + 48 + 20] = image[
            y - 20 : y + 20, x - 20 : x + 20
        ]
        self.assertLess(track(image, duplicate)["grip"][2], 0)
        blank = np.zeros_like(image)
        self.assertTrue(all(v[2] < 0 for v in track(blank, blank).values()))
        self.assertTrue(all(v[2] < 0 for v in track(image, blank).values()))

    def test_reject_invalid_input(self):
        with self.assertRaises(ValueError):
            track(np.zeros((512, 512), np.uint8), np.zeros((512, 512), np.uint8))


if __name__ == "__main__":
    unittest.main()
