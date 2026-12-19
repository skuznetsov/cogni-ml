"""Decoder feedback guards without requiring either model checkpoint."""
from pathlib import Path
import sys
import unittest

import mlx.core as mx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from qwen_image21_finetune_yale import fit, image_loss, pairing, preflight, spatial_loss, TARGETS


class FeedbackSpec(unittest.TestCase):
    def test_every_photo_targeted_once_without_self_pairs(self):
        angles = TARGETS + [(v, 10) for v in range(24)]
        p = pairing(angles, 28, 4081)
        np.testing.assert_array_equal(p, pairing(angles, 28, 4081))
        self.assertFalse(np.array_equal(p, pairing(angles, 28, 4082)))
        np.testing.assert_array_equal(np.sort(30 * p[:, 0] + p[:, 2]), np.arange(840))
        self.assertFalse(np.any(p[:, 1] == p[:, 2]))
        for i, s, t in p:
            if angles[t] in TARGETS:
                a, e = angles[t]
                self.assertEqual(angles[s], (-a, e))

    def test_local_defects_raise_loss_even_with_equal_mean(self):
        target = np.full((1, 192, 192, 1), 0.3, np.float32)
        target[0, 47:50, 55:58] = 1
        target[0, 81:111, 100:117] = 0.05
        rgb = np.repeat(target, 3, axis=-1)
        def cost(x):
            return image_loss(mx.array(x), mx.array(target)).item()
        self.assertLess(abs(cost(rgb)), 1e-6)
        for (a, b) in ((32, 66), (73, 122)):
            bad = rgb.copy()
            bad[:, a:b] = np.roll(bad[:, a:b], 5, axis=2)
            self.assertGreater(cost(bad), 1e-4)
        alpha = np.ones_like(target)
        self.assertGreater(cost(np.concatenate([rgb, alpha * 0.8], axis=3)), 0.02)

    def test_spatial_loss_rejects_missing_and_moved_signals(self):
        flat = np.full((1, 192, 192, 1), 0.5, np.float32)
        for ys, xs, value in [(slice(44, 47), slice(54, 57), 0.95),
                              (slice(81, 111), slice(78, 90), 0.1)]:
            target = flat.copy()
            target[:, ys, xs] = value
            def cost(data):
                return spatial_loss(mx.array(data), mx.array(target)).item()
            self.assertAlmostEqual(cost(target), 0, places=5)
            self.assertGreater(cost(flat), 1e-4)
            self.assertGreater(cost(np.roll(target, 12, axis=2)), cost(np.roll(target, 2, axis=2)))
            grad = mx.grad(lambda x: spatial_loss(x, mx.array(target)))(mx.array(flat))
            self.assertTrue(np.isfinite(np.asarray(grad)).all())
            self.assertLess(cost(flat - 1e-3 * np.asarray(grad)), cost(flat))

    def test_spatial_training_requires_decoder(self):
        with self.assertRaisesRegex(ValueError, "requires decoder weights"):
            fit(Path("."), Path("."), "qwen", None, spatial=True)

    def test_highlight_gradient_survives_saturation(self):
        target = mx.full((1, 192, 192, 1), 0.3)
        x = np.full((1, 192, 192, 3), 0.3, np.float32)
        x[0, 48, 54] = 1.2
        grad = mx.grad(lambda y: image_loss(y, target))(mx.array(x))
        self.assertTrue(np.all(np.asarray(grad)[0, 48, 54] > 0))

    def test_preflight_rejects_detach_and_native_mismatch(self):
        z = np.full((12, 12, 3), 0.2, np.float32)
        real = np.full((192, 192, 1), 180, np.uint8)
        png = np.full((192, 192, 3), 51, np.uint8)
        def decode(x):
            return mx.repeat(mx.repeat(x, 16, axis=2), 16, axis=1)
        ok = preflight(decode, z, real, png)
        self.assertLess(ok["after"], ok["before"])
        with self.assertRaisesRegex(ValueError, "preflight"):
            preflight(lambda x: mx.stop_gradient(decode(x)), z, real, png)
        with self.assertRaisesRegex(ValueError, "preflight"):
            preflight(decode, z, real, png + 20)


if __name__ == "__main__":
    unittest.main()
