import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from scene_fabric_controls import render


def packed(image):
    rgb = image.astype(np.uint32)
    return (rgb[..., 0] << 16) | (rgb[..., 1] << 8) | rgb[..., 2]


class SceneFabricControlsSpec(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        y, x = np.indices((512, 512))
        cls.mask = ((x - 256) / 176) ** 2 + ((y - 260) / 211) ** 2 < 1
        cls.mask &= ~(((x - 212) / 18) ** 2 + ((y - 224) / 29) ** 2 < 1)
        cls.images = {
            (layout, color, pattern): render(cls.mask, layout, color, pattern)
            for layout in range(3)
            for color in range(2)
            for pattern in range(2)
        }

    def test_geometry_and_background(self):
        for image in self.images.values():
            self.assertEqual(image.shape, (512, 512, 3))
            self.assertEqual(image.dtype, np.uint8)
            np.testing.assert_array_equal(image[~self.mask], self.images[0, 0, 0][~self.mask])

    def test_exact_histogram_and_channel_swap(self):
        for layout in range(3):
            for color in range(2):
                dots = self.images[layout, color, 0][self.mask]
                stripes = self.images[layout, color, 1][self.mask]
                np.testing.assert_array_equal(np.sort(packed(dots)), np.sort(packed(stripes)))
            for pattern in range(2):
                np.testing.assert_array_equal(
                    self.images[layout, 0, pattern][..., ::-1],
                    self.images[layout, 1, pattern],
                )

    def test_patterns_have_distinct_geometry(self):
        for layout in range(3):
            dots = (np.min(self.images[layout, 0, 0], axis=2) > 150) & self.mask
            stripes = (np.min(self.images[layout, 0, 1], axis=2) > 150) & self.mask
            self.assertTrue(0.08 < dots.sum() / self.mask.sum() < 0.22)
            # Stripes remain connected vertically for much longer than dots.
            dot_runs = (dots[6:] & dots[:-6]).sum() / dots.sum()
            stripe_runs = (stripes[6:] & stripes[:-6]).sum() / stripes.sum()
            self.assertGreater(stripe_runs, dot_runs + 0.10)

    def test_determinism_and_held_out_layouts(self):
        for layout in range(3):
            np.testing.assert_array_equal(
                render(self.mask, layout, 0, 0), self.images[layout, 0, 0]
            )
        for left, right in ((0, 1), (0, 2), (1, 2)):
            self.assertFalse(np.array_equal(self.images[left, 0, 0], self.images[right, 0, 0]))

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            render(self.mask.astype(np.uint8), 0, 0, 0)
        with self.assertRaises(ValueError):
            render(self.mask[:256], 0, 0, 0)
        for factors in ((3, 0, 0), (0, 2, 0), (0, 0, -1)):
            with self.assertRaises(ValueError):
                render(self.mask, *factors)


if __name__ == "__main__":
    unittest.main()
