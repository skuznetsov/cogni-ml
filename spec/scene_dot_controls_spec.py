"""CPU checks for analytical dot controls."""

import itertools
import unittest

import numpy as np

import scene_dot_controls as controls
from scene_fabric_probe import choose_rows


class DotControlsSpec(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = np.zeros((512, 512), dtype=bool)
        cls.source[32:480, 160:352] = True

    def test_layouts(self):
        masks = [controls.silhouette(self.source, i) for i in range(4)]
        np.testing.assert_array_equal(masks[0], self.source)
        np.testing.assert_array_equal(masks[1], self.source)
        for mask in masks:
            cells = mask.reshape(32, 16, 32, 16).mean(axis=(1, 3))
            self.assertGreaterEqual(np.count_nonzero(cells >= 0.98), 48)
        for i, j in ((0, 2), (0, 3), (2, 3)):
            self.assertGreater(np.count_nonzero(masks[i] ^ masks[j]), 5000)

    def test_matched_histograms_and_independence(self):
        for layout in range(4):
            mask = controls.silhouette(self.source, layout)
            tokens = np.zeros(1024, dtype=bool)
            tokens[choose_rows(mask)] = True
            selected = np.repeat(np.repeat(tokens.reshape(32, 32), 16, axis=0), 16, axis=1)
            for fabric, ink in itertools.product(range(2), repeat=2):
                a, da = controls.render(mask, layout, fabric, ink, 0, 1)
                b, db = controls.render(mask, layout, fabric, ink, 1, 0)
                self.assertEqual(da.sum(), db.sum())

                def histogram(rgb):
                    pixels = rgb[mask].astype(np.int64)
                    return np.sort(pixels @ np.array([65536, 256, 1]))

                np.testing.assert_array_equal(histogram(a), histogram(b))
                for region in (mask & selected, mask & ~selected):

                    def region_histogram(rgb):
                        pixels = rgb[region].astype(np.int64)
                        return np.sort(pixels @ np.array([65536, 256, 1]))

                    np.testing.assert_array_equal(region_histogram(a), region_histogram(b))
                np.testing.assert_array_equal(a[~mask], b[~mask])
            a, da = controls.render(mask, layout, 0, 0, 0, 0)
            for fabric, ink in ((1, 0), (0, 1), (1, 1)):
                b, db = controls.render(mask, layout, fabric, ink, 0, 0)
                np.testing.assert_array_equal(da, db)
                np.testing.assert_array_equal(a[~mask], b[~mask])
            _, dense = controls.render(mask, layout, 0, 0, 1, 1)
            self.assertGreater(dense.sum(), 3 * da.sum())

    def test_geometry(self):
        import cv2

        mask = controls.silhouette(self.source, 2)
        sizes = []
        for radius, density in itertools.product(range(2), repeat=2):
            _, dots = controls.render(mask, 2, 0, 0, radius, density)
            _, _, stats, _ = cv2.connectedComponentsWithStats(dots.astype(np.uint8))
            areas = stats[1:, cv2.CC_STAT_AREA]
            sizes.append(np.median(areas[areas > 15]))
        self.assertGreater(sizes[2], sizes[0] * 1.5)
        self.assertGreater(sizes[3], sizes[1] * 1.5)


if __name__ == "__main__":
    unittest.main()
