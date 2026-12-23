"""Equalizing the frozen lever probe must change complete center tokens only."""

import unittest

import numpy as np

from scene_pivot_challenge import neighbor_energy
from scene_pivot_equal import equalize, require_identical, check_outside
from scene_pivot_trace import center_rows, pack


class EqualCenterSpec(unittest.TestCase):
    def test_complete_rows_not_only_masked_subcells(self):
        rng = np.random.default_rng(921)
        for size, ch in ((32, 64), (64, 32)):
            mask = np.zeros((size, size), bool)
            mask[15, 16] = mask[17, 18] = True
            sources = rng.normal(size=(4, size, size, ch)).astype("<f4")
            packed = np.stack(
                [(pack(s) if size == 64 else s).reshape(1024, -1) for s in sources]
            )
            original = packed.copy()
            rows = center_rows(mask)
            result = equalize(packed, rows)
            self.assertEqual(original.tobytes(), packed.tobytes())
            target = original[:, rows].mean(axis=0, dtype=np.float64).astype("<f4")
            for z, before in zip(result, original):
                self.assertEqual(z[rows].tobytes(), target.tobytes())
                check_outside(before, z, rows)
            self.assertEqual((result != original).any(axis=-1).sum(), 8)
            self.assertEqual(
                result.tobytes(), equalize(packed[::-1], rows)[::-1].tobytes()
            )

    def test_signed_zero_outside_or_inside_is_detected(self):
        a = np.zeros((1024, 64), "<f4")
        b = a.copy()
        b[7, 0] = -0.0
        with self.assertRaises(ValueError):
            require_identical([a[[7]], b[[7]]])
        with self.assertRaises(ValueError):
            check_outside(a, b, [6])
        check_outside(a, b, [7])

    def test_ring_ignores_changed_pixels_and_nonadjacent_tokens(self):
        a = np.zeros((32, 32, 64), "<f4")
        b = a.copy()
        b[3, 3, 0], b[4, 3, 0], b[6, 4, 0] = 2, 1, 2
        image = np.zeros((512, 512, 3), np.uint8)
        other = image.copy()
        other[48, 48] = 1
        self.assertAlmostEqual(
            neighbor_energy(a, b, [image, other], [4 * 32 + 4]), 1 / 9
        )
        b[4, 4, 0] = 1
        with self.assertRaises(ValueError):
            neighbor_energy(a, b, [image, other], [4 * 32 + 4])

    def test_reject_missing_views_and_nonfinite_data(self):
        x = np.zeros((4, 1024, 64), "<f4")
        with self.assertRaises(ValueError):
            equalize(x[:3], [8])
        x[0, 3, 0] = np.nan
        with self.assertRaises(ValueError):
            equalize(x, [8])
