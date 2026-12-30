"""CPU tests for the trained Dory2 KV affine projector."""
import io
import unittest
from unittest.mock import patch

import numpy as np

from kv_projection_fit import _projection_operator, prepare, project


def synthetic_pair(mode, seed=2718, rows=72, held=13):
    """Make an expressive low-rank affine mapping with a held-out split."""
    rng = np.random.default_rng(seed)
    latent_width = 7
    latent = rng.normal(size=(rows + held, latent_width))
    if mode == "head":
        x = np.empty((rows + held, 2, 8, 128), dtype=np.float32)
        y = np.empty_like(x)
        for head in range(8):
            source = latent @ rng.normal(size=(latent_width, 256))
            target = latent @ rng.normal(size=(latent_width, 256))
            source += rng.normal(size=(1, 256))
            target += rng.normal(size=(1, 256))
            x[:, :, head, :] = source.reshape(rows + held, 2, 128)
            y[:, :, head, :] = target.reshape(rows + held, 2, 128)
    else:
        source = latent @ rng.normal(size=(latent_width, 2048))
        target = latent @ rng.normal(size=(latent_width, 2048))
        source += rng.normal(size=(1, 2048))
        target += rng.normal(size=(1, 2048))
        x = source.reshape(rows + held, 2, 8, 128).astype(np.float32)
        y = target.reshape(rows + held, 2, 8, 128).astype(np.float32)
    return x[:rows], y[:rows], x[rows:], y[rows:]


class ProjectionTests(unittest.TestCase):
    def test_feature_space_operator_matches_primal_ridge(self):
        rng = np.random.default_rng(17)
        x = rng.normal(size=(19, 11))
        x -= x.mean(axis=0)
        x /= x.std(axis=0)
        ridge = 0.035
        operator = _projection_operator(x, ridge)
        gram = x.T @ x / len(x) + ridge * np.eye(x.shape[1])
        expected = np.linalg.solve(gram, x.T / len(x))
        np.testing.assert_allclose(operator, expected, rtol=1e-12, atol=1e-12)

    def test_synthetic_affine_fit_and_serialized_precision(self):
        for mode in ("head", "dense"):
            with self.subTest(mode=mode):
                x_train, y_train, x_held, y_held = synthetic_pair(mode)
                weight, bias = prepare(x_train, mode, ridge=1e-7).fit(y_train)
                prediction = project(x_held, weight, bias)
                self.assertEqual(prediction.shape, x_held.shape)
                self.assertEqual(prediction.dtype, np.dtype(np.float32))
                self.assertEqual(weight.dtype, np.dtype(np.float16))
                self.assertEqual(bias.dtype, np.dtype(np.float32))
                relative_rmse = np.linalg.norm(prediction - y_held) / np.linalg.norm(y_held)
                self.assertLess(relative_rmse, 0.01)

                stream = io.BytesIO()
                np.savez(stream, weight=weight, bias=bias)
                stream.seek(0)
                with np.load(stream) as saved:
                    np.testing.assert_array_equal(
                        project(x_held, saved["weight"], saved["bias"]), prediction)
                if mode == "head":
                    self.assertEqual(weight.shape, (8, 256, 256))
                    self.assertEqual(bias.shape, (8, 256))
                    self.assertEqual(weight.nbytes + bias.nbytes, 1_056_768)
                else:
                    self.assertEqual(weight.shape, (2048, 2048))
                    self.assertEqual(bias.shape, (2048,))
                    self.assertEqual(weight.nbytes + bias.nbytes, 8_396_800)

    def test_explicit_projection_layout(self):
        rng = np.random.default_rng(19)
        x = rng.normal(size=(5, 2, 8, 128)).astype(np.float32)
        weight = (rng.normal(size=(8, 256, 256)) * 0.01).astype(np.float16)
        bias = rng.normal(size=(8, 256)).astype(np.float32)
        actual = project(x, weight, bias)
        expected = np.empty_like(x)
        for head in range(8):
            features = np.concatenate((x[:, 0, head], x[:, 1, head]), axis=1)
            result = features @ weight[head].astype(np.float32).T + bias[head]
            expected[:, 0, head] = result[:, :128]
            expected[:, 1, head] = result[:, 128:]
        np.testing.assert_allclose(actual, expected, rtol=2e-6, atol=2e-6)

        dense_weight = (rng.normal(size=(2048, 2048)) * 0.001).astype(np.float16)
        dense_bias = rng.normal(size=2048).astype(np.float32)
        actual = project(x, dense_weight, dense_bias)
        expected = (x.reshape(5, 2048) @ dense_weight.astype(np.float32).T
                    + dense_bias).reshape(x.shape)
        np.testing.assert_allclose(actual, expected, rtol=2e-6, atol=2e-6)

    def test_operator_is_built_once_and_reused_across_target_slots(self):
        rng = np.random.default_rng(23)
        x = rng.normal(size=(40, 2, 8, 128)).astype(np.float32)
        original_solve = np.linalg.solve
        with patch("numpy.linalg.solve", wraps=original_solve) as solve:
            head_fit = prepare(x, "head", 0.02)
            self.assertEqual(solve.call_count, 8)
            for slot in range(8):
                y = (x * (1.0 + slot / 8.0) + slot).astype(np.float32)
                head_fit.fit(y)
            self.assertEqual(solve.call_count, 8)

        with patch("numpy.linalg.solve", wraps=original_solve) as solve:
            dense_fit = prepare(x, "dense", 0.02)
            self.assertEqual(solve.call_count, 1)
            for slot in range(8):
                y = (x * (1.0 + slot / 8.0) - slot).astype(np.float32)
                dense_fit.fit(y)
            self.assertEqual(solve.call_count, 1)

    def test_collinear_and_constant_variance_columns_remain_finite(self):
        rng = np.random.default_rng(101)
        x = rng.normal(size=(36, 2, 8, 128)).astype(np.float32)
        x[:, 0, :, 0] = x[:, 1, :, 1]
        x[:, :, :, 2] = 4.0
        y = (0.4 * x + rng.normal(scale=0.01, size=x.shape)).astype(np.float32)
        y[:, 0, :, 3] = 2.75
        weight, bias = prepare(x, "head", ridge=0.05).fit(y)
        prediction = project(x, weight, bias)
        self.assertTrue(np.isfinite(weight).all())
        self.assertTrue(np.isfinite(bias).all())
        self.assertTrue(np.isfinite(prediction).all())
        np.testing.assert_allclose(prediction[:, 0, :, 3], 2.75, atol=1e-5)

        zero_ridge_weight, zero_ridge_bias = prepare(x[:12], "head", ridge=0.0).fit(y[:12])
        self.assertTrue(np.isfinite(zero_ridge_weight).all())
        self.assertTrue(np.isfinite(zero_ridge_bias).all())

    def test_constant_input_and_target_reduce_to_bias(self):
        x = np.zeros((7, 2, 8, 128), dtype=np.float32)
        y = np.full_like(x, 3.25)
        weight, bias = prepare(x, "head", ridge=0.1).fit(y)
        output = project(x, weight, bias)
        self.assertFalse(np.any(weight))
        np.testing.assert_array_equal(output, y)
        self.assertEqual(weight.nbytes + bias.nbytes, 1_056_768)

    def test_invalid_shapes_dtypes_modes_and_values_are_rejected(self):
        x = np.zeros((4, 2, 8, 128), dtype=np.float32)
        with self.assertRaises(ValueError):
            prepare(np.zeros((4, 8), dtype=np.float32), "head", 0.1)
        with self.assertRaises(ValueError):
            prepare(x.astype(np.int32), "head", 0.1)
        with self.assertRaises(ValueError):
            prepare(x, "other", 0.1)
        for ridge in (-0.1, np.nan, np.inf, True, "0.1"):
            with self.subTest(ridge=ridge), self.assertRaises(ValueError):
                prepare(x, "head", ridge)
        bad_x = x.copy()
        bad_x[0, 0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            prepare(bad_x, "head", 0.1)

        fitted = prepare(x, "head", 0.1)
        with self.assertRaises(ValueError):
            fitted.fit(np.zeros((3, 2, 8, 128), dtype=np.float32))
        with self.assertRaises(ValueError):
            fitted.fit(np.zeros((4, 8, 128), dtype=np.float32))
        weight, bias = fitted.fit(x)
        with self.assertRaises(ValueError):
            project(x[:, :, :, :127], weight, bias)
        with self.assertRaises(ValueError):
            project(x, weight.astype(np.float32), bias)
        with self.assertRaises(ValueError):
            project(x, weight, bias.astype(np.float64))
        with self.assertRaises(ValueError):
            project(x, weight[:, :255], bias)


if __name__ == "__main__":
    unittest.main()
