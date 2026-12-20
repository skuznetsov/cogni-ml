"""Falsifiers for masked optimization and source-only geometry."""

import unittest

import mlx.core as mx
import numpy as np

from qwen_image21_phase_lbfgs import minimize, geometry, constraints, pick


class TestRefinement(unittest.TestCase):
    def test_inactive_bytes_and_line_search_budget(self):
        x = np.array([[2.0, 3.0], [-0.0, 1.0]], np.float32)
        seen = []

        def quadratic(z):
            seen.append(1)
            return mx.sum(z * z), mx.zeros((3,))

        z, stats = minimize(quadratic, x, np.array([True, False]), 8, 16.0)
        self.assertLessEqual(len(seen), 8)
        self.assertLess(stats["updates"], stats["calls"] - 1)
        self.assertEqual(z[1].tobytes(), x[1].tobytes())
        self.assertLess(np.linalg.norm(z[0]), 0.00001)

    def test_empty_nonfinite(self):
        x = np.ones((2, 2), np.float32)
        for mask in (np.zeros(2, bool), np.ones(2, bool)):
            with self.assertRaises(ValueError):
                minimize(
                    lambda z: (mx.sum(z * float("nan")), mx.zeros(3)), x, mask, 5, 1.0
                )

    def test_feasibility_outweighs_loss(self):
        self.assertLess(pick(0.1, [0, 0, 0]), pick(0.01, [0, 0.01, 0]))
        self.assertLess(pick(0.1, [0, 0, 0]), pick(0.2, [0, 0, 0]))

    def test_aperture_and_border(self):
        rgb = np.zeros((1, 32, 32, 3), "f")
        rgb[:, 10:23, 10:23] = 1
        rgb[:, 14:19, 14:19] = 0
        regions = np.asarray(geometry(mx.array(rgb)))
        self.assertEqual(regions[..., 0].sum(), 25)
        self.assertEqual(regions[0, 10, 10, 1], 1)
        self.assertEqual(regions[0, 16, 16, 1], 0)
        rgb[:, 10:15, 15] = 0
        self.assertEqual(np.asarray(geometry(mx.array(rgb)))[..., 0].sum(), 0)
        rgb[:, 10:15, 0] = 1
        with self.assertRaises(ValueError):
            geometry(mx.array(rgb))

    def test_bounds_respect_pose_and_respond_to_hidden_opacity(self):
        im = np.ones((1, 32, 32, 4), "f")
        im[:, 15, 15, :3] = 0
        bands = np.zeros((1, 32, 32, 2), "f")
        bands[:, 15, 15] = 1
        shift = np.roll(im, (3, -2), axis=(1, 2))

        def evaluate(z):
            return constraints(mx.array(im), z, mx.array(bands), -2, 3)

        zero, residual = evaluate(mx.array(shift))
        self.assertEqual(float(zero), 0)
        np.testing.assert_array_equal(np.asarray(residual), 0)
        shift[:, 18, 13] = [0.7, 0.5, 1.0, 0.4]
        (loss, residual), gradient = mx.value_and_grad(evaluate)(mx.array(shift))
        self.assertGreater(float(loss), 0)
        self.assertTrue((np.asarray(residual) > 0).all())
        self.assertLess(float(gradient[0, 18, 13, 3]), 0)
        self.assertGreater(float(gradient[0, 18, 13, 0]), 0)

    def test_bad_warm_start_and_nonopaque_source(self):
        from qwen_image21_phase_lbfgs import solve

        src = np.zeros((12, 12, 64), "f")
        rgba = np.zeros((1, 192, 192, 4), "f")
        rgba[:, 84:100, 84:100, :3] = 1

        def decode(_):
            return mx.array(rgba)

        bad = src.copy()
        bad[0, 0] = 1
        with self.assertRaisesRegex(ValueError, "inactive"):
            solve(decode, src, bad, 1, 0, "rgb", 3, 1.0)
        with self.assertRaisesRegex(ValueError, "opaque"):
            solve(decode, src, src.copy(), 1, 0, "bounds", 3, 1.0)

    def test_invalid_moves_and_duplicate_input(self):
        from qwen_image21_phase_lbfgs import solve, run
        import tempfile
        from types import SimpleNamespace
        from pathlib import Path

        for dx, mode in ((0, "rgb"), (191, "rgb"), (True, "rgb"), (2, "bad")):
            with self.assertRaises(ValueError):
                solve(None, None, None, dx, 0, mode, 16, 0.08)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "rows.json").write_text('[{"key":"duplicate"},{"key":"duplicate"}]')
            with self.assertRaisesRegex(ValueError, "duplicate"):
                run(SimpleNamespace(root=root, keys=None))
