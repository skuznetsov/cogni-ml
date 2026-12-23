"""Controls for the complementary input split and matched branch doses."""

import unittest

import numpy as np

from scene_pivot_split import footprint, separate, verify_partition
from scene_pivot_split_audit import check_patch
from scene_pivot_trace import balanced_transplant, signed_step, transplant


class SplitSpec(unittest.TestCase):
    def test_pixel_boundary_and_center_overlap(self):
        a = np.zeros((512, 512, 3), np.uint8)
        b = a.copy()
        b[15, 15, 1] = 1
        b[16, 16, 2] = 1
        self.assertEqual(np.flatnonzero(footprint([a, b], [1])).tolist(), [0, 33])
        for pair, center in (([a, b], [33]), ([a, a], [1])):
            with self.assertRaises(ValueError):
                footprint(pair, center)

    def test_complementarity_for_both_packing_widths(self):
        mask = np.arange(1024) % 3 == 0
        rng = np.random.default_rng(16)
        for width in (64, 128):
            z = rng.standard_normal((2, 1024, width), dtype=np.float32)
            parts = separate(z, mask)
            for key, active in (("support", mask), ("context", ~mask)):
                self.assertEqual(
                    parts[key][:, active].tobytes(), z[:, active].tobytes()
                )
                midpoint = z[:, ~active].astype(float).mean(0).astype("<f4")
                for view in parts[key]:
                    self.assertEqual(view[~active].tobytes(), midpoint.tobytes())
            parts["support"][:, 1, 0] = [0.0, -0.0]
            with self.assertRaises(ValueError):
                verify_partition(z, parts, mask)

    def test_empty_difference_rejected(self):
        z = np.zeros((2, 1024, 64), "<f4")
        z[1, 7, 1] = 1
        with self.assertRaises(ValueError):
            separate(z, np.arange(1024) == 7)

    def test_reciprocal_equal_norm_and_legacy_full_exchange(self):
        rng = np.random.default_rng(21)
        a, b = rng.standard_normal((2, 2, 5, 128), dtype=np.float32)
        full = np.linalg.norm(signed_step(a, b))
        for x, y in ((a, b), (b, a)):
            np.testing.assert_array_equal(
                balanced_transplant(x, y, full), transplant(x, y)
            )
            small = full * 0.14
            shifted = balanced_transplant(x, y, small)
            self.assertLess(check_patch(x, y, shifted, small), 1e-5)
            np.testing.assert_allclose(
                shifted.astype(float).mean(0),
                x.astype(float).mean(0),
                rtol=0,
                atol=2e-7,
            )

    def test_invalid_or_unrepresentable_strength_rejected(self):
        a = np.ones((2, 1, 8), "<f4")
        b = a.copy()
        b[0] += 1
        for target in (-1, 0, 2, float("nan"), 1e-12):
            with self.assertRaises(ValueError):
                balanced_transplant(a, b, target)
        with self.assertRaises(ValueError):
            balanced_transplant(a, a, 1)


if __name__ == "__main__":
    unittest.main()
