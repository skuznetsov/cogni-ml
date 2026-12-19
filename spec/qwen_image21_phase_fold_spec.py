"""Falsifiers for lossless phase ordering and learned spatial skips."""

import unittest
import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
import numpy as np
from qwen_image21_phase_fold import FoldStudent, space_to_depth, depth_to_space


class FoldChecks(unittest.TestCase):
    def test_direct_coordinates_and_roundtrip(self):
        raw = np.arange(2 * 32 * 48 * 3, dtype="f").reshape(2, 32, 48, 3)
        x = mx.array(raw)
        for factor in (2, 8, 16):
            got = space_to_depth(x, factor)
            ref = np.concatenate(
                [
                    raw[:, dy::factor, dx::factor]
                    for dy in range(factor)
                    for dx in range(factor)
                ],
                axis=-1,
            )
            np.testing.assert_array_equal(np.asarray(got), ref)
            np.testing.assert_array_equal(np.asarray(depth_to_space(got, factor)), raw)

    def test_invalid_layouts(self):
        for fn, x, k in [
            (space_to_depth, mx.ones((1, 3, 4, 2)), 2),
            (depth_to_space, mx.ones((1, 3, 4, 7)), 2),
            (space_to_depth, mx.ones((1, 4, 4, 2)), 0),
            (depth_to_space, mx.ones((1, 2, 4)), 2),
        ]:
            with self.assertRaises(ValueError):
                fn(x, k)

    def test_skip_paths_and_zero_head(self):
        for codec, size, channels in (("qwen", 12, 64), ("ideogram", 24, 32)):
            mx.random.seed(913)
            model = FoldStudent(codec)
            x = mx.random.normal((1, 192, 192, 12))
            p = mx.random.normal((1, size, size, channels + 2))
            y = model(x, p)
            self.assertEqual(y.shape, (1, size, size, channels))
            self.assertEqual(float(mx.max(mx.abs(y))), 0.0)
            with self.assertRaises(ValueError):
                model(x, p[:, :-1])
            model.out.weight = mx.random.normal(model.out.weight.shape) * 0.005
            _, g = nn.value_and_grad(model, lambda m: mx.mean(mx.square(m(x, p))))(
                model
            )
            grads = dict(tree_flatten(g))
            for prefix in ("direct", "coarse", "expand", "levels.0", "join"):
                grad = grads[prefix + ".weight"]
                self.assertTrue(mx.all(mx.isfinite(grad)).item())
                self.assertGreater(float(mx.sum(mx.abs(grad))), 0.0)


if __name__ == "__main__":
    unittest.main()
