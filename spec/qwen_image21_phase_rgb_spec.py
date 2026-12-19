"""Falsifiers for local RGB frequency supervision."""

import unittest

import mlx.core as mx
import numpy as np

from qwen_image21_phase_frequency import bands, errors
from qwen_image21_phase_rgb import rgb_bands, rgb_errors


class RGBPhaseSpec(unittest.TestCase):
    def setUp(self):
        y, x = np.mgrid[:32, :36]
        wave = (0.2 * np.cos(np.pi * x / 2) + 0.1 * np.sin(2 * np.pi * y / 3)).astype(
            "f"
        )
        self.wave = mx.array(
            np.broadcast_to(wave[None, :, :, None], (1, 32, 36, 3)).copy()
        )

    def test_isoluminant_color_change(self):
        # Red and green changes cancel in the original luminance projection.
        delta = mx.array([1.0, -0.2126 / 0.7152, 0.0])
        target = self.wave * delta
        self.assertLess(float(mx.max(mx.abs(bands(target)))), 1e-6)
        amp, phase = np.asarray(rgb_errors(rgb_bands(-target), rgb_bands(target)))[0]
        self.assertLess(abs(amp), 1e-6)
        self.assertGreater(phase, 0.05)

    def test_stripe_inversion_and_scale(self):
        ref = rgb_bands(self.wave)
        np.testing.assert_allclose(np.asarray(rgb_errors(ref, ref)), 0, atol=2e-6)
        amp, phase = np.asarray(rgb_errors(rgb_bands(-self.wave), ref))[0]
        self.assertLess(abs(amp), 1e-6)
        self.assertGreater(phase, 0.05)
        amp, phase = np.asarray(rgb_errors(rgb_bands(self.wave * 0.5), ref))[0]
        self.assertGreater(amp, 0.01)
        self.assertLess(abs(phase), 1e-4)

    def test_no_wrap_and_roll(self):
        image = np.zeros((1, 32, 36, 3), "f")
        image[:, :, -2] = 1
        response = np.asarray(rgb_bands(mx.array(image)))
        self.assertGreater(np.abs(response).max(), 0.01)
        self.assertEqual(np.abs(response[:, :, :, :3]).max(), 0)
        shifted = mx.roll(self.wave, 1, axis=2)
        self.assertGreater(
            float(rgb_errors(rgb_bands(shifted), rgb_bands(self.wave))[0, 1]), 0.05
        )

    def test_flat_gradient_and_missing_channels(self):
        flat = mx.ones_like(self.wave)
        np.testing.assert_allclose(
            np.asarray(rgb_errors(rgb_bands(flat), rgb_bands(flat))), 0, atol=2e-6
        )
        ref = rgb_bands(self.wave * mx.array([1.0, 0.0, 0.0]))
        g = mx.grad(lambda x: mx.sum(rgb_errors(rgb_bands(x), ref)))(
            mx.zeros_like(self.wave)
        )
        self.assertTrue(np.all(np.isfinite(np.asarray(g))))
        self.assertLess(float(mx.sum(g * self.wave * mx.array([1.0, 0.0, 0.0]))), 0)
        self.assertEqual(float(mx.max(mx.abs(g[..., 1:]))), 0)

    def test_grayscale_parity_and_shape(self):
        b = rgb_bands(self.wave)
        self.assertEqual(b.shape, (1, 3, 20, 24, 8, 2))
        np.testing.assert_allclose(
            np.asarray(b[:, 0]), np.asarray(bands(self.wave)), atol=2e-6
        )
        pred = self.wave * 0.6
        np.testing.assert_allclose(
            np.asarray(rgb_errors(rgb_bands(pred), b)),
            np.asarray(errors(bands(pred), bands(self.wave))),
            atol=2e-6,
        )

    def test_informative_channels_equal_weight(self):
        target = self.wave * mx.array([1.0, 0.2, 0.0])
        pred = target * mx.array([-1.0, 1.0, 0.0])
        result = np.asarray(rgb_errors(rgb_bands(pred), rgb_bands(target)))
        one = np.asarray(rgb_errors(rgb_bands(-self.wave), rgb_bands(self.wave)))
        np.testing.assert_allclose(result, one / 2, atol=2e-6)


if __name__ == "__main__":
    unittest.main()
