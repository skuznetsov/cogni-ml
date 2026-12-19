"""Discriminators for subcells and the three independent visible losses."""

import unittest
import mlx.core as mx
import mlx.nn as nn
import numpy as np

from qwen_image21_phase_multi import MultiStudent, densify, fold
from qwen_image21_phase_regional import shifted_label, visible_errors, objective


class MultiSpec(unittest.TestCase):
    def test_subcell_coordinate_roundtrip(self):
        x = mx.arange(2 * 4 * 6 * 12).reshape(2, 4, 6, 12)
        high = densify(x)
        self.assertEqual(high.shape, (2, 8, 12, 3))
        for y in range(2):
            for z in range(2):
                k = (2 * y + z) * 3
                np.testing.assert_array_equal(high[:, y::2, z::2], x[..., k : k + 3])
        np.testing.assert_array_equal(fold(high), x)

    def test_zero_start_and_gradients_reach_all_scales(self):
        mx.random.seed(78)
        for n, c in ((12, 64), (24, 32)):
            net = MultiStudent(c)
            x = mx.random.normal((2, n, n, 5 * c + 8))
            pred = net(x)
            self.assertEqual(pred.shape, (2, n, n, c))
            self.assertEqual(float(mx.abs(pred).max()), 0.0)
            net.out.weight = mx.random.normal(net.out.weight.shape) * 0.01
            _, g = nn.value_and_grad(net, lambda model: mx.mean(model(x) ** 2))(net)
            for key in ("fine", "native", "coarse"):
                value = float(mx.abs(g[key]["weight"]).sum())
                self.assertTrue(0 < value < float("inf"), (key, value))

    def test_no_wrap_and_disjoint_partition(self):
        a = np.zeros((32, 32, 3), np.uint8)
        a[6:26, 6:26] = [3, 10, 210]
        for dx, dy in ((9, 0), (0, -9), (-9, 0), (0, 9)):
            ref, masks = shifted_label(a, dx, dy)
            self.assertTrue((masks.sum(-1) == 1).all())
            self.assertTrue((masks.sum((0, 1)) > 0).all())
            self.assertEqual(masks[16 + dy, 16 + dx, 0], 1)
            self.assertEqual(
                masks[16 + dy, 6 + dx, 1] if dx >= 0 else masks[16 + dy, 25 + dx, 1], 1
            )
            self.assertEqual(masks[0, 0, 2], 1)
            self.assertEqual(int((ref[..., 2] > 0).sum()), 17 * 20)
        with self.assertRaises(ValueError):
            shifted_label(np.zeros_like(a), 1, 0)

    def test_small_and_large_regions_have_equal_per_pixel_response(self):
        a = np.zeros((48, 48, 3), np.uint8)
        a[15:33, 15:33] = 255
        _, regions = shifted_label(a, 3, 0)
        masks = mx.array(regions[None])
        zeros = mx.zeros((1, 48, 48, 3))
        errors = visible_errors(zeros + 0.1, zeros, masks)
        self.assertEqual(errors.shape, (1, 4))
        np.testing.assert_allclose(np.asarray(errors), float(errors[0, 0]), rtol=1e-4)
        np.testing.assert_allclose(
            np.asarray(visible_errors(zeros, zeros, masks)), 0, atol=1e-7
        )
        for k, (y, x) in enumerate(((23, 23), (23, 18), (5, 5))):
            defect = np.zeros(zeros.shape, "f")
            defect[0, y, x] = 0.25
            err = visible_errors(mx.array(defect), zeros, masks)
            self.assertGreater(float(err[0, k]), 0)
            for other in set(range(3)) - {k}:
                self.assertAlmostEqual(float(err[0, other]), 0, places=7)
            grad = mx.grad(
                lambda p: objective(
                    visible_errors(p, zeros, masks), mx.array(0.0), "regional"
                )
            )(mx.array(defect))
            self.assertGreater(float(grad[0, y, x, 0]), 0)

    def test_global_control_and_regional_use_different_terms(self):
        x = mx.array([[1.0, 2.0, 3.0, 4.0]])
        self.assertAlmostEqual(float(objective(x, 0.0, "multi")), 4.0)
        self.assertAlmostEqual(float(objective(x, 0.0, "regional")), 1.65, places=5)
        self.assertAlmostEqual(float(objective(x, 1.0, "regional")), 1.8, places=5)


if __name__ == "__main__":
    unittest.main()
