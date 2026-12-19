"""Check the nested source basis, training boundary and input widening."""

import unittest

import mlx.core as mx
import numpy as np

from qwen_image21_phase_carry import project_basis
from qwen_image21_phase_channels import nested_basis, training_covariance
from qwen_image21_phase_fold import FoldStudent


class ChannelTests(unittest.TestCase):
    def test_nested_basis_and_inverse(self):
        rng = np.random.default_rng(133)
        kernel = rng.normal(size=(4, 3, 3, 128)).astype("f")
        a = rng.normal(size=(200, 128))
        cov = np.cov(a.T)
        basis = nested_basis(kernel, cov)
        self.assertEqual(basis.shape, (128, 128))
        np.testing.assert_array_equal(basis[:, :12], project_basis(kernel))
        np.testing.assert_allclose(basis.T @ basis, np.eye(128), atol=2e-6)
        np.testing.assert_allclose((a @ basis) @ basis.T, a, atol=2e-6)
        taps = kernel[:3].reshape(27, -1)
        np.testing.assert_allclose(taps @ basis[:, 27:], 0, atol=2e-6)
        values = np.diag(basis.T @ cov @ basis)[27:]
        self.assertTrue(np.all(np.diff(values) < 1e-6))
        kernel[3] += 1000
        np.testing.assert_array_equal(basis, nested_basis(kernel, cov))

    def test_minibatch_gather_matches_independent_shift(self):
        from qwen_image21_phase_local import ShiftedFields
        from qwen_image21_phase_carry import shift

        field = mx.arange(5 * 7 * 9 * 3).reshape(5, 7, 9, 3)
        moves = [(4, 0, -2), (1, 3, 0), (0, -4, 0), (1, 0, 2)]
        original = mx.concatenate(
            [shift(field[i : i + 1], dx, dy) for i, dx, dy in moves]
        )
        lazy = ShiftedFields(field, moves)
        for idx in (slice(1, 4), mx.array([2, 1, 1, 0])):
            np.testing.assert_array_equal(
                np.asarray(lazy[idx]), np.asarray(original[idx])
            )
        with self.assertRaises(ValueError):
            ShiftedFields(field, [(5, 0, 0)])

    def test_stats_discard_validation(self):
        x = np.random.default_rng(29).normal(size=(80, 3, 4, 11)).astype("f")
        expected = np.cov(x[:72].reshape(-1, 11).T, bias=True)
        x[72:] = 1e15
        np.testing.assert_allclose(training_covariance(x), expected, atol=1e-9)

    def test_widening_no_initial_effect_and_nonzero_gradient(self):
        import mlx.nn as nn
        from mlx.utils import tree_flatten

        for codec, s, c, width in (("qwen", 16, 64, 144), ("ideogram", 8, 32, 128)):
            mx.random.seed(913)
            small = FoldStudent(codec)
            mx.random.seed(913)
            big = FoldStudent(codec, width)
            for name, value in tree_flatten(small.parameters()):
                wide = dict(tree_flatten(big.parameters()))[name]
                if name in ("levels.0.weight", "direct.weight"):
                    wide = wide.reshape(value.shape[0], -1, width)
                    self.assertEqual(float(mx.max(mx.abs(wide[..., 12:]))), 0)
                    wide = wide[..., :12].reshape(value.shape)
                np.testing.assert_array_equal(np.asarray(value), np.asarray(wide))
            small.out.weight = big.out.weight = mx.random.normal((c, 192)) * 0.01
            x = mx.random.normal((1, 2 * s, 2 * s, width))
            q = mx.random.normal((1, 2, 2, c + 2))
            np.testing.assert_allclose(
                np.asarray(small(x[..., :12], q)), np.asarray(big(x, q)), atol=2e-5
            )
            _, grad = nn.value_and_grad(big, lambda m: mx.mean(mx.square(m(x, q))))(big)
            for key in ("levels.0.weight", "direct.weight"):
                w = dict(tree_flatten(grad))[key]
                self.assertGreater(
                    float(mx.max(mx.abs(w.reshape(w.shape[0], -1, width)[..., 12:]))), 0
                )
            with self.assertRaises(ValueError):
                big(x[..., :12], q)
            with self.assertRaises(ValueError):
                FoldStudent(codec, 27)


if __name__ == "__main__":
    unittest.main()
