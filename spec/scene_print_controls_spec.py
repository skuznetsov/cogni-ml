"""CPU checks for folded print registration and held-out dress layouts."""

import unittest

import numpy as np

from scene_print_controls import render


def components(mask):
    """Find four-connected print components without a vision dependency."""
    remaining = set(zip(*np.nonzero(mask)))
    found = []
    while remaining:
        queue = [remaining.pop()]
        pixels = []
        while queue:
            y, x = queue.pop()
            pixels.append((y, x))
            for p in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                if p in remaining:
                    remaining.remove(p)
                    queue.append(p)
        found.append(np.asarray(pixels))
    return found


class PrintControlsSpec(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.original = np.zeros((512, 512), dtype=bool)
        cls.original[30:480, 155:355] = True

    def test_registration_and_no_spill(self):
        for layout in range(4):
            source, dress, dots = render(self.original, layout)
            self.assertEqual(source.shape, (512, 512, 3))
            self.assertEqual(source.dtype, np.uint8)
            self.assertEqual(dress.dtype, np.bool_)
            self.assertEqual(dots.dtype, np.bool_)
            self.assertTrue(dots.any())
            self.assertFalse((dots & ~dress).any())
            # White pixels are exactly the returned print within the garment.
            np.testing.assert_array_equal(dress & (source[:, :, 1] > 100), dots)
            for mode in ("larger", "denser", "flat"):
                image, mask, print_mask = render(self.original, layout, mode)
                np.testing.assert_array_equal(mask, dress)
                self.assertFalse((print_mask & ~mask).any())
                np.testing.assert_array_equal(source[~dress], image[~dress])
                # All non-print pixels retain identical lighting and pigment.
                common = dress & ~dots & ~print_mask
                np.testing.assert_array_equal(source[common], image[common])
                np.testing.assert_array_equal(mask & (image[:, :, 1] > 100), print_mask)
                if mode != "flat":
                    self.assertFalse((dots & ~print_mask).any())
                    self.assertGreater(print_mask.sum(), dots.sum())

    def test_held_out_shapes_and_phase(self):
        _, a, da = render(self.original, 0)
        _, b, db = render(self.original, 1)
        np.testing.assert_array_equal(a, self.original)
        np.testing.assert_array_equal(b, self.original)
        self.assertGreater(np.count_nonzero(da ^ db), 3000)
        _, c, dc = render(self.original, 2)
        _, d, dd = render(self.original, 3)
        for first, second in ((a, c), (a, d), (c, d)):
            self.assertGreater(np.count_nonzero(first ^ second), 5000)
        self.assertGreater(np.count_nonzero(dc ^ dd), 3000)

    def test_dense_inserts_horizontal_midpoints(self):
        _, _, flat = render(self.original, 0, "flat")
        # Even row y=360 has original centers at multiples of 21 and
        # additional centers halfway between them. Odd rows are staggered.
        for x in (210, 220, 221, 231, 241, 242):
            self.assertTrue(flat[360, x])
        self.assertFalse(flat[360, 215])
        self.assertTrue(flat[378, 220])
        self.assertTrue(flat[378, 231])
        self.assertFalse(flat[369, 220])

    def test_folds_deform_print_and_flat_is_a_real_ablation(self):
        _, _, folded = render(self.original, 0, "denser")
        _, _, flat = render(self.original, 0, "flat")
        self.assertGreater(np.count_nonzero(folded ^ flat), 10000)

        def interior_components(mask):
            return [
                p
                for p in components(mask)
                if 175 < p[:, 1].mean() < 335 and 310 < p[:, 0].mean() < 450
            ]

        bent_dots = interior_components(folded)
        flat_dots = interior_components(flat)
        self.assertGreater(len(bent_dots), 50)
        bent_areas = np.array([len(p) for p in bent_dots])
        flat_areas = np.array([len(p) for p in flat_dots])
        self.assertGreater(np.percentile(bent_areas, 90) - np.percentile(bent_areas, 10), 20)
        self.assertLess(np.ptp(flat_areas), 5)
        # Vertical displacement varies across the cloth, even at one row.
        offsets = [abs((p[:, 0].mean() + 9) % 18 - 9) for p in bent_dots]
        self.assertGreater(np.percentile(offsets, 90), 3)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            render(self.original, 4)
        with self.assertRaises(ValueError):
            render(self.original, 0, "unknown")
        with self.assertRaises(ValueError):
            render(np.zeros((512, 512), dtype=bool), 0)
        with self.assertRaises(ValueError):
            render(self.original.astype(np.uint8), 0)


if __name__ == "__main__":
    unittest.main()
