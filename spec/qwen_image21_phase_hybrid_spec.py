"""Adversarial checks for a source-only, phase-sensitive second stage."""

import unittest

import mlx.core as mx
import numpy as np

from qwen_image21_phase_hybrid_probe import footprint
from qwen_image21_phase_feature_teacher import optimize
from qwen_image21_phase_carry import shift
from qwen_image21_phase_refine import aligned
from qwen_image21_phase_hybrid import (
    carriers,
    repeat_weights,
    response_loss,
    solve,
    validate_seed,
)


class HybridTests(unittest.TestCase):
    def test_same_amplitude_opposite_phase_and_translation(self):
        for axis in (1, 2):
            wave = np.cos(np.arange(44) * np.pi / 2).astype("f")
            rgb = mx.array(0.5 + 0.3 * wave.reshape(1, -1, 1, 1)) * mx.ones(
                (1, 44, 44, 3)
            )
            if axis == 2:
                rgb = rgb.transpose(0, 2, 1, 3)
            dx, dy = (0, -3) if axis == 1 else (5, 0)
            src, moved = aligned(rgb, shift(rgb, dx, dy), dx, dy)
            w = repeat_weights(src)
            self.assertAlmostEqual(float(response_loss(moved - src, w)), 0.0, places=6)
            self.assertAlmostEqual(
                float(response_loss(1 - moved - src, w)), 0.18, places=5
            )
            g = mx.grad(lambda r: response_loss(r - src, w))(mx.full(src.shape, 0.5))
            self.assertGreater(float(mx.max(mx.abs(g))), 0.0)
            self.assertTrue(np.isfinite(np.asarray(g)).all())

    def test_footprint_preserves_mass_and_excludes_unseen_strips(self):
        ref = mx.array(np.cos(np.arange(40) * np.pi / 2).astype("f"))[
            None, :, None, None
        ] * mx.ones((1, 40, 36, 3))
        for dx, dy in [(4, 0), (-3, 0), (0, 5), (0, -2)]:
            fp = footprint(ref, dx, dy)
            self.assertAlmostEqual(float(fp.sum()), 1.0, places=5)
            overlap = aligned(ref, ref, dx, dy)[0]
            self.assertEqual(np.count_nonzero(fp), int(np.prod(overlap.shape[1:3])))
            self.assertEqual(float(fp[0 if dy < 0 else -1, 0 if dx < 0 else -1]), 0.0)

    def test_no_band_from_flat_plane_or_single_step(self):
        rgb = mx.zeros((1, 32, 30, 3))
        for image in (rgb, mx.concatenate([rgb, rgb + 1], axis=1)):
            w = repeat_weights(image)
            self.assertEqual(float(response_loss(image, w)), 0.0)
        with self.assertRaises(ValueError):
            carriers(rgb[:, :10])

    def test_corrupt_warm_start(self):
        src = np.zeros((12, 12, 5), "f")
        mask = np.zeros((12, 12), bool)
        mask[2:4, 2:4] = True
        z = src.copy()
        z[mask] = 1
        validate_seed(src, z, z, mask)
        bad = z.copy()
        bad[0, 0, 0] = -0.0
        with self.assertRaises(ValueError):
            validate_seed(src, z, bad, mask)
        with self.assertRaises(ValueError):
            validate_seed(src, src, z, mask)
        with self.assertRaises(ValueError):
            validate_seed(src, z, z, np.zeros_like(mask))

    def test_bypass_byte_identity(self):
        src = np.zeros((12, 12, 5), "f")
        shifted = src + 1
        validate_seed(src, shifted, shifted, None)
        with self.assertRaises(ValueError):
            validate_seed(src, shifted, src, None)

    def test_features_contribute_when_rgb_has_no_gradient(self):
        # The fourth channel is visible to the field objective alone.
        def decode(z, return_features=False):
            rgb = z[..., :3]
            return (rgb, z) if return_features else rgb

        source = mx.zeros((1, 18, 24, 4))
        source[:, :, 6:10, 3] = 0.5
        mask = mx.zeros((1, 18, 24, 1), dtype=mx.bool_)
        mask[:, :, 5:14] = True
        field = shift(source, 2, 0)
        for hybrid in (False, True):
            _, _, z, _, _ = solve(
                decode,
                source,
                source,
                decode(source),
                source,
                mx.eye(4),
                mask,
                2,
                0,
                hybrid=hybrid,
                lr=0.06,
            )
            if hybrid:
                self.assertLess(
                    float(mx.sum((z - field) ** 2)),
                    float(mx.sum((source - field) ** 2)),
                )
                np.testing.assert_array_equal(
                    np.asarray(decode(z)), np.asarray(decode(source))
                )
            else:
                np.testing.assert_array_equal(np.asarray(z), np.asarray(source))

    def test_restart_schedule(self):
        src = mx.zeros((1, 2, 2, 1))
        mask = mx.array([[[[True], [False]], [[False], [True]]]])

        def loss(x):
            return mx.mean((x - 1) ** 2)

        _, mid, last, _, _ = optimize(loss, src, src, mask, steps=16, lr=0.06)
        self.assertLess(float(loss(last)), float(loss(mid)))
        self.assertEqual(float(last[0, 0, 1, 0]), 0.0)
        for n, r in ((8, 0.1), (16, float("nan")), (16, -0.01)):
            with self.assertRaises(ValueError):
                optimize(loss, src, src, mask, steps=n, lr=r)


if __name__ == "__main__":
    unittest.main()
