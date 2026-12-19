"""Checks for signed feature transport and frozen-decoder feature taps."""

import unittest
from unittest.mock import patch

import mlx.core as mx
import numpy as np

from qwen_image21_phase_carry import Cache, project_basis, shift
from qwen_image21_phase_carry_bench import correct, verify_pair
from qwen_image21_phase_local import LocalStudent, proposal
from qwen_image21_phase_student import Source


class CarryChecks(unittest.TestCase):
    def test_positive_negative_and_no_wrap(self):
        x = np.arange(5 * 7 * 3).reshape(1, 5, 7, 3).astype("f")
        for dx, dy in ((0, 0), (1, 0), (-2, 0), (0, 2), (0, -3)):
            want = x.take(np.arange(5) - dy, 1, mode="clip").take(
                np.arange(7) - dx, 2, mode="clip"
            )
            np.testing.assert_array_equal(np.asarray(shift(mx.array(x), dx, dy)), want)
        for dx, dy in [(1, 1), (0.2, 0), (0, -5)]:
            with self.assertRaises(ValueError):
                shift(mx.array(x), dx, dy)

    def test_projection_excludes_alpha(self):
        kernel = np.random.default_rng(2).normal(size=(4, 3, 3, 64)).astype("f")
        basis = project_basis(kernel)
        kernel[3] += 10
        np.testing.assert_allclose(project_basis(kernel), basis)
        np.testing.assert_allclose(basis.T @ basis, np.eye(12), atol=2e-6)

    def fixture(self, c):
        z = np.full((12, 12, c), -0.0, "f")
        state = Cache(
            Source(z, np.array([5]), np.array([3])), mx.zeros((1, 192, 192, 12))
        )
        stats = (None, None, np.zeros(1 if c == 128 else 0))
        base = z.copy()
        base[3:6, 4:7] = 1
        old = base.copy()
        old[3:6, 4:7] += 0.5
        return state, stats, base, old

    def test_zero_head_preserves_previous_student_and_units(self):
        for c, codec in ((64, "qwen"), (128, "ideogram")):
            state, stats, base, old = self.fixture(c)
            with patch("qwen_image21_phase_carry_bench.move", return_value=(base, old)):
                for method in ("carry_luma", "static_rgb"):
                    _, z = correct(
                        state, 0, 5, None, None, stats, method, LocalStudent(codec)
                    )
                    self.assertEqual(z.tobytes(), old.tobytes())

                def residual(field, q):
                    np.testing.assert_array_equal(np.asarray(q[0]), proposal(old, 0, 5))
                    return mx.full(q.shape[:-1] + (q.shape[-1] - 2,), 0.25)

                _, z = correct(state, 0, 5, None, None, stats, "carry_rgb", residual)
                want = old.copy()
                want[3:6, 4:7] += 0.25
                self.assertEqual(z.tobytes(), want.tobytes())

    def test_stride_bypasses_residual(self):
        for c, stride in ((64, 16), (128, 8)):
            state, stats, _, _ = self.fixture(c)
            for dx, dy in ((0, 0), (-stride, 0), (0, stride)):
                _, z = correct(
                    state,
                    dx,
                    dy,
                    lambda src, x, y: (None, src),
                    None,
                    stats,
                    "carry_rgb",
                    self.fail,
                )
                self.assertEqual(z.tobytes(), state.source.z.tobytes())

    def test_invalid_correction_fails(self):
        state, stats, base, old = self.fixture(64)
        with patch("qwen_image21_phase_carry_bench.move", return_value=(base, old)):
            with self.assertRaises(ValueError):
                correct(
                    state,
                    1,
                    0,
                    None,
                    None,
                    stats,
                    "carry_rgb",
                    lambda f, q: mx.full((1, 12, 12, 64), float("nan")),
                )

    def test_color_controls_require_same_initial_state(self):
        initial = dict(sha256="same")
        before = {"object": 1, "contour": 1, "background": 1, "global": 1, "latent": 1}
        info = dict(
            initial="same", seed=719, epochs=4, teacher_sha256="teacher", before=before
        )
        verify_pair(info, dict(info, before=dict(before, phase=2)), initial)
        for change in (
            dict(initial="wrong"),
            dict(epochs=2),
            dict(before=dict(before, contour=2)),
        ):
            with self.assertRaises(ValueError):
                verify_pair(info, dict(info, **change), initial)


if __name__ == "__main__":
    unittest.main()
