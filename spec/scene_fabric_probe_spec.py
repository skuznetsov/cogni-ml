"""Check factorial identifiability, signed transfer and intervention constraints."""

import unittest
import numpy as np
from scene_fabric_probe import (
    PALETTE,
    choose_rows,
    contrasts,
    coordinates,
    donor,
    changed,
    site,
)
from scene_fabric_stability import stability


class FabricProbeSpec(unittest.TestCase):
    def test_joint_coordinates_reject_correlated_leakage(self):
        # Direct dot products would leak 80% of a pure color change into print.
        axes = np.array([[1, 0, 0], [0.8, 0.6, 0]])
        x = np.array([7, 3, 5]) + np.array(PALETTE) @ axes
        np.testing.assert_allclose(contrasts(x), axes)
        np.testing.assert_allclose(coordinates(axes, x - x.mean(0)), np.array(PALETTE) - 0.5)
        with self.assertRaises(ValueError):
            coordinates([axes[0], axes[0]], x)

    def test_an_interaction_is_not_a_main_effect(self):
        samples = [[1, 1], [-1, -1], [-1, -1], [1, 1]]
        np.testing.assert_array_equal(contrasts(samples), np.zeros((2, 2)))

    def test_single_factor_reverse_is_signed(self):
        for bits in PALETTE:
            for i in (0, 1):
                paired = donor(bits, i)
                self.assertNotEqual(paired[i], bits[i])
                self.assertEqual(paired[1 - i], bits[1 - i])
                self.assertEqual(donor(paired, i), bits)
        self.assertEqual(site(5), dict(branch="ffn", layer=2))

    def test_rows_exclude_patches_crossing_silhouette(self):
        mask = np.zeros((512, 512), bool)
        mask[32:224, 32:224] = True
        rows = choose_rows(mask)
        self.assertEqual(rows, sorted(set(rows)))
        self.assertEqual(len(rows), 48)
        self.assertTrue(all(2 <= row // 32 < 14 and 2 <= row % 32 < 14 for row in rows))
        with self.assertRaises(ValueError):
            choose_rows(np.zeros_like(mask))

    def test_shuffle_preserves_norm_and_broadcast_is_per_token(self):
        r = np.random.default_rng(5)
        a = r.normal(size=(6, 10)).astype("f4")
        for shape in ((6, 10), (10,)):
            d = r.normal(size=shape)
            p = changed(a, d)
            q = changed(a, d[..., r.permutation(10)])
            self.assertAlmostEqual(np.linalg.norm(p - a), np.linalg.norm(q - a), places=5)
            np.testing.assert_allclose(p - a, np.broadcast_to(d, a.shape), atol=1e-6)
        with self.assertRaises(ValueError):
            changed(a, np.zeros_like(a))

    def test_scale_independent_training_contrasts(self):
        basis = np.array(PALETTE, dtype=float)
        other = np.array([basis, basis[:, ::-1]]).transpose(1, 0, 2)
        first = np.stack([basis, basis], axis=1)
        result = stability(first, other * 500)
        np.testing.assert_allclose(result, [[1, -1], [1, -1]])


if __name__ == "__main__":
    unittest.main()
