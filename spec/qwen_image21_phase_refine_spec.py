"""Source-only overlap tests for the optional latent correction."""

import unittest

import mlx.core as mx
import numpy as np

from qwen_image21_phase_refine import aligned, support, refine


class RefineSpec(unittest.TestCase):
    def test_offsets_never_wrap(self):
        a = mx.arange(12).reshape(1, 3, 4, 1)
        for d in (-2, -1, 1, 2):
            for dx, dy in ((d, 0), (0, d)):
                p, q = aligned(a, a, dx, dy)
                self.assertEqual(p.shape[1:3], (3 - abs(dy), 4 - abs(dx)))
                np.testing.assert_equal(
                    np.asarray(q - p), np.full(q.shape, dx + dy * 4)
                )

    def test_support_includes_origin_destination_and_ring(self):
        a = np.zeros((1, 192, 192, 3), dtype="f")
        a[0, 64:75, 64:78] = 1
        mask = np.asarray(support(mx.array(a), -10, 0))[0, ..., 0]
        self.assertTrue(mask[3:6, 2:6].all())
        self.assertFalse(mask[:, :2].any())
        self.assertFalse(mask[:, 6:].any())

    def test_local_update_improves_shift_without_modifying_exterior(self):
        def decode(z):
            return mx.repeat(mx.repeat(z, 16, axis=1), 16, axis=2)

        z = np.zeros((1, 12, 12, 3), dtype="f")
        z[:, 4, 6] = 0.8
        bad = z + 0.12
        source, initial = mx.array(z), mx.array(bad)
        gated, result, log = refine(decode, source, initial, 4, 0, 8, 0.05)
        self.assertLess(log["after"], log["before"])
        np.testing.assert_array_equal(np.asarray(result[:, :2]), z[:, :2])
        np.testing.assert_array_equal(np.asarray(gated[:, :2]), z[:, :2])


if __name__ == "__main__":
    unittest.main()
