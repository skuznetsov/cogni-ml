"""A sharp, inverted texture must not pass as a recovered engraving."""

import unittest
import mlx.core as mx
import numpy as np
from qwen_image21_phase_frequency import bands, errors


class FrequencySpec(unittest.TestCase):
    def setUp(self):
        yy, xx = np.mgrid[:32, :36]
        self.wave = mx.array(
            np.repeat(
                (0.24 * np.cos(np.pi * xx / 2) + 0.12 * np.sin(2 * np.pi * yy / 3))[
                    None, :, :, None
                ],
                3,
                axis=-1,
            ).astype("f")
        )

    def test_invalid_phase_and_magnitude(self):
        ref = bands(self.wave)

        def check(x):
            return np.asarray(errors(bands(x), ref))[0]

        np.testing.assert_allclose(check(self.wave), 0, atol=2e-6)
        amp, phase = check(-self.wave)
        self.assertLess(amp, 1e-6)
        self.assertGreater(phase, 0.05)
        amp, phase = check(0.5 * self.wave)
        self.assertGreater(amp, 0.01)
        self.assertLess(phase, 1e-4)

    def test_zero_prediction_has_a_directed_gradient(self):
        ref = bands(self.wave)
        g = mx.grad(lambda x: mx.sum(errors(bands(x), ref)))(mx.zeros_like(self.wave))
        self.assertTrue(np.all(np.isfinite(np.asarray(g))))
        self.assertLess(float(mx.sum(g * self.wave)), 0)

    def test_flat_images_and_independent_batch(self):
        ref = bands(self.wave)
        flat = mx.ones_like(self.wave)
        self.assertLess(float(mx.max(mx.abs(bands(flat)))), 1e-6)
        u = errors(bands(flat), bands(flat))
        self.assertLess(float(mx.max(mx.abs(u))), 1e-6)
        pair = mx.concatenate([self.wave, flat])
        np.testing.assert_allclose(
            np.asarray(errors(bands(-pair), bands(pair)))[0],
            np.asarray(errors(bands(-self.wave), ref))[0],
            atol=1e-6,
        )

    def test_no_wrapping(self):
        x = np.zeros(self.wave.shape, "f")
        x[:, :, -2, :] = 1
        y = np.asarray(bands(mx.array(x)))
        self.assertGreater(np.abs(y).max(), 0.01)
        self.assertEqual(np.abs(y[:, :, :3]).max(), 0)


class DetailTeacherSpec(unittest.TestCase):
    def test_matched_objectives_and_guard(self):
        from qwen_image21_phase_regional import objective

        d = mx.array([[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]])
        normal = float(objective(d, 0.4, "regional"))
        self.assertAlmostEqual(float(objective(d, 0.4, "continued")), normal)
        for arm in ("spectral", "guided"):
            self.assertAlmostEqual(
                float(objective(d, 0.4, arm)), normal + 0.35 * 5 + 0.45 * 6, places=5
            )
            g = mx.grad(lambda x: objective(x, 0.4, arm))(d)
            np.testing.assert_allclose(
                np.asarray(g)[0], [0.50, 0.35, 0.15, 0.0, 0.35, 0.45], atol=1e-6
            )

    def test_teacher_binding(self):
        import tempfile
        from pathlib import Path
        from qwen_image21_phase_regional import teacher_id

        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "teacher.log").write_text('{"key":"c","detail":true}\n')
            (d / "out/qwen").mkdir(parents=True)
            target = d / "out/qwen/c_refined.f32"
            target.write_bytes(b"aaa")
            with self.assertRaises(ValueError):
                teacher_id(d, "qwen", "spectral")
            with self.assertRaises(ValueError):
                teacher_id(d, "ideogram", "guided")
            first = teacher_id(d, "qwen", "guided")
            target.write_bytes(b"aab")
            self.assertNotEqual(first, teacher_id(d, "qwen", "guided"))

    def test_continue_only_from_supported_tokens_and_no_change_on_bypass(self):
        from qwen_image21_phase_teacher import continued
        from qwen_image21_phase_refine import support

        def decode(z):
            return mx.repeat(mx.repeat(z, 16, axis=1), 16, axis=2)

        z = np.zeros((12, 12, 3), "f")
        z[5, 6] = 1
        active = np.asarray(support(decode(mx.array(z[None])), 4, 0))[0, ..., 0]
        prev = z.copy()
        prev[active] += 0.02
        for detail in (True, False):
            exact, log = continued(None, z, prev, prev, 16, 0, detail)
            self.assertEqual(exact.tobytes(), prev.tobytes())
            self.assertTrue(log["bypass"])
            result, info = continued(decode, z, prev, prev, 4, 0, detail)
            self.assertEqual(result[~active].tobytes(), z[~active].tobytes())
            self.assertLess(info["after"], info["before"])
        bad = prev.copy()
        bad[0, 0] = 1
        for dx, dy in ((4, 0), (0, 16), (5, 2), (17, 0)):
            with self.assertRaises(ValueError):
                continued(None, z, prev, bad, dx, dy, True)


if __name__ == "__main__":
    unittest.main()
