"""Reject reversed transport, insensitive features and out-of-support edits."""

import unittest

import mlx.core as mx
import numpy as np

from qwen_image21_phase_carry import shift
from qwen_image21_phase_feature_teacher import field_loss, optimize, projection, moves


class FeatureTeacherTests(unittest.TestCase):
    def test_shift_sign_and_only_overlapping_samples(self):
        rng = np.random.default_rng(943)
        field = mx.array(rng.normal(size=(1, 9, 12, 32)).astype("f"))
        w = mx.ones((1, 9, 12, 1))
        for x, y in [(3, 0), (0, -2), (-1, 0), (0, 2)]:
            exact = shift(field, x, y)
            self.assertAlmostEqual(float(field_loss(field, exact, w, x, y)), 0)
            wrong = shift(field, -x, -y)
            self.assertGreater(float(field_loss(field, wrong, w, x, y)), 1)
        changed = np.asarray(shift(field, 3, 0)).copy()
        changed[:, :, :3] = 100
        self.assertAlmostEqual(float(field_loss(field, mx.array(changed), w, 3, 0)), 0)

    def test_final_channel_gradient(self):
        target = mx.zeros((1, 5, 6, 32))
        w = mx.ones((1, 5, 6, 1))
        e = np.zeros(target.shape, dtype="f")
        e[0, 2, 3, -1] = 1.0
        direction = mx.array(e)

        def loss(t):
            return field_loss(target, direction * t, w, 1, 0)

        g = float(mx.grad(loss)(mx.array(0.2)))
        self.assertGreater(g, 0)
        self.assertAlmostEqual(g, float((loss(0.201) - loss(0.199)) / 0.002), places=5)

    def test_known_target_is_limited_to_support(self):
        from qwen_image21_phase_feature_probe import known_inside

        src = np.arange(12, dtype="f").reshape(2, 2, 3)
        src[0, 0, 0] = -0.0
        mask = np.array([[False, True], [True, False]])
        z = known_inside(src, -src, mask)
        self.assertEqual(z[~mask].tobytes(), src[~mask].tobytes())
        self.assertEqual(z[mask].tobytes(), (-src[mask]).tobytes())
        with self.assertRaises(ValueError):
            known_inside(src, -src, mask[:1])

    def test_mask_and_checkpoints(self):
        z = mx.zeros((1, 2, 2, 1))
        mask = mx.array([[[[True], [False]], [[True], [False]]]])

        def loss(t):
            return mx.mean((t - 1) ** 2)

        initial, early, final, _, _ = optimize(loss, z, mx.full(z.shape, -0.5), mask)
        for t in initial, early, final:
            np.testing.assert_array_equal(np.asarray(t)[:, :, 1], 0)
        self.assertLess(float(loss(early)), float(loss(initial)))
        self.assertLess(float(loss(final)), float(loss(early)))

    def test_wrong_basis_or_scale(self):
        k = np.random.default_rng(89).normal(size=(3, 3, 3, 48)).astype("f")
        b = np.linalg.qr(k.reshape(27, -1).T, mode="complete")[0][:, :32]
        sd = np.ones(32, dtype="f")
        self.assertEqual(projection(k, b, sd).shape, (48, 32))
        for mat, scale in [
            (b[:, :12], sd),
            (b, sd * 0),
            (np.roll(b, 1, 0), sd),
            (b * 2, sd),
        ]:
            with self.assertRaises(ValueError):
                projection(k, mat, scale)

    def test_reject_labels_and_invalid_paths_or_moves(self):
        r = dict(key="p01x", dx=1, dy=0)
        self.assertEqual(moves([r]), [r])
        for rows in [
            [dict(r, b=1)],
            [r, r],
            [dict(r, key="../test")],
            [dict(r, dy=2)],
            [dict(r, dx=0.5)],
            [dict(r, dy=192, dx=0)],
            [dict(r, dx=-191)],
        ]:
            with self.assertRaises(ValueError):
                moves(rows)


if __name__ == "__main__":
    unittest.main()
