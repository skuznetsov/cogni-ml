"""MLX checks for subcell motion, grid layouts and split isolation."""

import unittest

import mlx.core as mx
import numpy as np

import qwen_image21_phase_fit as fit


class PhaseFitSpec(unittest.TestCase):
    def test_subcells_for_every_phase(self):
        for stride in (8, 16):
            h = np.arange(stride * 2 * 4 * stride * 3).reshape(stride, 2, 4, stride, 3)
            moved = np.asarray(fit.slots(mx.array(h), mx.arange(stride)))
            for d in range(stride):
                oracle = np.concatenate([h[d, :, :1], h[d]], axis=1).reshape(2, -1, 3)
                oracle = oracle[:, stride - d : 5 * stride - d]
                np.testing.assert_array_equal(moved[d].reshape(2, -1, 3), oracle)

    def test_ideogram_feature_order_and_affine(self):
        rng = np.random.default_rng(15)
        data = rng.normal(size=(2, 12, 12, 128)).astype(np.float32)
        offset = rng.uniform(-0.3, 0.3, 128).astype(np.float32)
        affine = np.stack([offset, offset + rng.uniform(0.3, 0.9, 128).astype(np.float32)])
        lattice = fit.unpack(data, affine)
        for i in range(4):
            sl = slice(i * 32, (i + 1) * 32)
            expected = (data[..., sl] - offset[sl]) / (affine[1, sl] - offset[sl])
            np.testing.assert_array_equal(lattice[:, i // 2 :: 2, i % 2 :: 2], expected)
        np.testing.assert_allclose(fit.pack(lattice, affine), data, atol=5e-7)

    def test_integer_bypass_and_no_wrap(self):
        z = np.arange(12 * 12 * 2, dtype=np.float32).reshape(12, 12, 2)
        for d in (-80, -16, 0, 16, 80):
            a, b = fit.translate(z, 0, d, {}, None, None)
            expected = z[(np.arange(12) - d // 16).clip(0, 11)]
            self.assertEqual(b.tobytes(), expected.tobytes())
            np.testing.assert_array_equal(a, b)
        with self.assertRaises(ValueError):
            fit.translate(z, 1, 1, {}, None, None)

    def test_signed_canonicalization(self):
        rows = [
            dict(identity=i, split=s, x=x, y=y)
            for i, s in enumerate(("train", "val"))
            for x, y in ((0, 0), (15, 0), (0, 5))
        ]
        self.assertEqual(fit.pair_indices(rows, "x", "train"), [(0, 1, 15), (1, 0, -15)])
        self.assertEqual(fit.pair_indices(rows, "y", "val"), [(3, 5, 5), (5, 3, -5)])
        z = np.arange(6 * 12 * 12, dtype=np.float32).reshape(6, 12, 12, 1)
        for stride in (8, 16):
            a, p, b = fit.dataset(rows, z, "x", "train", stride)
            np.testing.assert_array_equal(np.asarray(p), [15 % stride, 1])
            np.testing.assert_array_equal(np.asarray(a)[1], fit.pull(z[1], -15 // stride))
            np.testing.assert_array_equal(np.asarray(b)[1], z[0])


if __name__ == "__main__":
    unittest.main()
