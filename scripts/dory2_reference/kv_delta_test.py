import itertools
import unittest

import numpy as np

from kv_delta import page_counts, patch_gains


class DeltaTests(unittest.TestCase):
    def test_budget_and_optimum_with_alignment(self):
        # Three delta records and one P8 share this partial page. Padding
        # affects the baseline and is available to the optimizer for free.
        modes = np.array([[1, 1, 0, 1]], dtype='u1')
        gains = np.array([[10, 8, 6, 6, 5, 4, 2, 1], [5, 4, 3, 1, 0, 0, 0, 0],
                          [1, 1, 0, 0, 0, 0, 0, 0]], dtype='d')
        def size(ns):
            return (144 + 3*72 + sum((3*n+3)//4*4 for n in ns) + 15)//16*16
        def reward(ns):
            return sum(g[:n].sum() for g, n in zip(gains, ns))
        for percent in (0, 25, 50, 100):
            allowed = size([0]*3) + (size([4]*3)-size([0]*3))*percent//100
            counts = page_counts(modes, gains, percent)
            self.assertEqual(counts[0, 2], 0)
            chosen = counts[modes == 1].astype(int)
            self.assertLessEqual(size(chosen), allowed)
            self.assertEqual(reward(chosen), max(reward(ns) for ns in
                itertools.product(range(9), repeat=3) if size(ns) <= allowed))

    def test_pages_and_zero_gain(self):
        modes = np.zeros((18, 8), dtype='u1')
        modes[:8] = 2
        modes[8:17] = 1
        gains = np.zeros((72, 8))
        self.assertFalse(page_counts(modes, gains, 100).any())
        gains[5] = 10
        gains[-1] = 2
        n = page_counts(modes, gains, 50)
        np.testing.assert_array_equal(page_counts(np.asfortranarray(modes), gains, 50), n)
        self.assertEqual(n.sum(), 16)
        self.assertEqual(n[8, 5], 8)
        self.assertEqual(n[16, 7], 8)
        self.assertFalse(page_counts(modes*0, gains[:0], 50).any())
        for invalid in (-1, 101):
            with self.assertRaises(ValueError):
                page_counts(modes, gains, invalid)

    def test_gain_matches_single_change_to_full_error(self):
        rng = np.random.default_rng(120)
        a = rng.random((2, 3, 5))
        p8, p4, original = rng.normal(size=(3, 5, 2, 12))
        modes = np.array([[0, 1], [1, 2], [2, 0], [1, 0], [2, 1]], dtype='u1')
        error = rng.normal(size=(2, 3, 12))
        ids, gains = patch_gains(a, error, original, p8, p4, modes, 0)
        mixed = np.choose(modes[..., None], [p8, p4, original])
        def sse(v):
            return np.sum((error + a @ (v-p8).transpose(1, 0, 2))**2)
        for i, (r, h) in enumerate(np.argwhere(modes == 1)):
            self.assertEqual(len(set(ids[i])), 8)
            for c, gain in zip(ids[i], gains[i]):
                changed = mixed.copy()
                changed[r, h, c] = original[r, h, c]
                self.assertAlmostEqual(sse(mixed)-sse(changed), gain, places=11)


if __name__ == '__main__':
    unittest.main()
