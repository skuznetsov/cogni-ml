"""CPU checks for attention-output-aware KV value exception selection."""

import itertools
import unittest

import numpy as np

from kv_value_opt import optimize


def total_error(weights, error_p8, values, p8, p4, modes, indices):
    """Independent direct reconstruction used to check the optimizer result."""
    values64 = values.astype(np.float64)
    p864 = p8.astype(np.float64)
    p464 = p4.astype(np.float64)
    result = error_p8.astype(np.float64).copy()
    for row, mode in enumerate(modes):
        if mode == 1:
            delta = p464[row] - p864[row]
            result += weights[:, row, None] * delta[None, :]
            if indices.shape[1]:
                restore = p464[row] - values64[row]
                result[:, indices[row]] -= weights[:, row, None] * restore[indices[row]][None, :]
        elif mode == 2:
            result += weights[:, row, None] * (values64[row] - p864[row])[None, :]
    return result


class KVValueOptimizerTests(unittest.TestCase):
    def test_one_p4_row_matches_exhaustive_two_channel_choice(self):
        rng = np.random.default_rng(1802)
        query_count, channel_count = 4, 6
        weights = rng.uniform(.05, .9, size=(query_count, 1))
        error_p8 = rng.normal(0, .6, size=(query_count, channel_count))
        values = rng.normal(0, 1, size=(1, channel_count)).astype(np.float16)
        p4 = (values.astype(np.float32) +
              np.array([[.9, -.6, .3, -1.1, .5, .15]], dtype=np.float32)).astype(np.float16)
        p8 = values.copy()
        modes = np.array([1], dtype=np.int8)

        indices, error = optimize(weights, error_p8, values, p8, p4, modes, n=2, sweeps=1)
        candidates = []
        for pair in itertools.combinations(range(channel_count), 2):
            candidate_indices = np.array([pair], dtype=np.int32)
            candidate_error = total_error(weights, error_p8, values, p8, p4, modes, candidate_indices)
            candidates.append((float(np.sum(candidate_error * candidate_error)), pair))
        expected_sse, expected_pair = min(candidates)

        self.assertEqual(set(indices[0]), set(expected_pair))
        self.assertAlmostEqual(float(np.sum(error * error)), expected_sse, places=12)
        np.testing.assert_allclose(error, total_error(weights, error_p8, values, p8, p4, modes, indices), atol=1e-12)

    def test_single_coordinate_choice_uses_all_query_heads(self):
        # Both query heads share one KV row; the summed output residual decides.
        weights = np.array([[1.0], [.55]], dtype=np.float64)
        error_p8 = np.array([[0., 0., 0.], [0., 5., 0.]], dtype=np.float64)
        values = np.zeros((1, 3), dtype=np.float16)
        p4 = np.array([[1., 1., .2]], dtype=np.float16)
        p8 = values.copy()
        modes = np.array([1], dtype=np.int8)

        indices, error = optimize(weights, error_p8, values, p8, p4, modes, n=1, sweeps=1)
        exhaustive = []
        for channel in range(3):
            choice = np.array([[channel]], dtype=np.int32)
            candidate = total_error(weights, error_p8, values, p8, p4, modes, choice)
            exhaustive.append((np.sum(candidate * candidate), channel))
        self.assertEqual(indices[0, 0], min(exhaustive)[1])
        np.testing.assert_allclose(error, total_error(weights, error_p8, values, p8, p4, modes, indices))

    def test_mixed_modes_report_full_error_and_zero_fill_non_p4(self):
        weights = np.array([[.2, .7, .1], [.5, .2, .3]], dtype=np.float32)
        error_p8 = np.array([[.4, -.1, .8], [-.2, .7, .3]], dtype=np.float32)
        values = np.array([[1., 2., 3.], [4., 5., 6.], [7., 8., 9.]], dtype=np.float16)
        p8 = np.array([[2., 1., 3.], [40., 50., 60.], [-7., -8., -9.]], dtype=np.float16)
        p4 = np.array([[10., 20., 30.], [4., 6., 8.], [70., 80., 90.]], dtype=np.float16)
        modes = np.array([0, 1, 2], dtype=np.int8)
        snapshots = [a.copy() for a in (weights, error_p8, values, p8, p4, modes)]

        indices, error = optimize(weights, error_p8, values, p8, p4, modes, n=1)

        self.assertEqual(indices.shape, (3, 1))
        self.assertEqual(indices.dtype, np.dtype(np.int32))
        np.testing.assert_array_equal(indices[[0, 2]], np.zeros((2, 1), dtype=np.int32))
        self.assertEqual(error.dtype, np.dtype(np.float64))
        np.testing.assert_allclose(error, total_error(weights, error_p8, values, p8, p4, modes, indices), atol=1e-12)
        for before, after in zip(snapshots, (weights, error_p8, values, p8, p4, modes)):
            np.testing.assert_array_equal(after, before)

    def test_float16_operands_are_subtracted_after_float64_cast(self):
        weights = np.array([[.5]], dtype=np.float32)
        error_p8 = np.zeros((1, 2), dtype=np.float32)
        values = np.array([[.125, 2.]], dtype=np.float16)
        p4 = np.array([[2048., 2.25]], dtype=np.float16)
        p8 = values.copy()
        modes = np.array([1], dtype=np.int8)

        no_exceptions, baseline = optimize(weights, error_p8, values, p8, p4, modes, n=0)
        self.assertEqual(no_exceptions.shape, (1, 0))
        self.assertEqual(baseline[0, 0], .5 * (2048. - .125))
        indices, restored = optimize(weights, error_p8, values, p8, p4, modes, n=1)
        self.assertEqual(indices[0, 0], 0)
        self.assertEqual(restored[0, 0], 0.)

    def test_sweeps_are_no_worse_than_largest_value_error_initialization(self):
        rng = np.random.default_rng(773)
        query_count, row_count, channel_count = 5, 7, 9
        weights = rng.normal(0, .3, size=(query_count, row_count)).astype(np.float32)
        error_p8 = rng.normal(size=(query_count, channel_count)).astype(np.float32)
        values = rng.normal(size=(row_count, channel_count)).astype(np.float16)
        p8 = (values.astype(np.float32) + rng.normal(0, .4, size=values.shape)).astype(np.float16)
        p4 = (values.astype(np.float32) + rng.normal(0, .8, size=values.shape)).astype(np.float16)
        modes = np.array([1, 0, 1, 2, 1, 0, 1], dtype=np.int8)
        n = 3

        initial = np.zeros((row_count, n), dtype=np.int32)
        delta4 = p4.astype(np.float64) - values.astype(np.float64)
        for row in np.flatnonzero(modes == 1):
            initial[row] = np.argsort(-np.abs(delta4[row]), kind="stable")[:n]
        initial_error = total_error(weights, error_p8, values, p8, p4, modes, initial)

        indices, error = optimize(weights, error_p8, values, p8, p4, modes, n=n, sweeps=3)
        self.assertLessEqual(float(np.sum(error * error)), float(np.sum(initial_error * initial_error)))
        for row in np.flatnonzero(modes == 1):
            self.assertEqual(len(set(indices[row].tolist())), n)
        np.testing.assert_allclose(error, total_error(weights, error_p8, values, p8, p4, modes, indices), atol=1e-11)

    def test_ridge_can_prefer_large_local_error_without_changing_error_report(self):
        weights = np.ones((1, 1), dtype=np.float32)
        error_p8 = np.array([[-2., 0., 0.]], dtype=np.float32)
        values = np.zeros((1, 3), dtype=np.float16)
        p8 = values.copy()
        p4 = np.array([[2., 1., .8]], dtype=np.float16)
        modes = np.array([1], dtype=np.int8)

        ordinary_indices, ordinary_error = optimize(weights, error_p8, values, p8, p4, modes, n=1)
        ridge_indices, ridge_error = optimize(weights, error_p8, values, p8, p4, modes, n=1, ridge=10.)
        initial_indices, initial_error = optimize(weights, error_p8, values, p8, p4, modes, n=1, sweeps=0)

        self.assertEqual(ordinary_indices[0, 0], 1)
        self.assertEqual(ridge_indices[0, 0], 0)
        self.assertEqual(initial_indices[0, 0], 0)
        np.testing.assert_allclose(ridge_error, total_error(weights, error_p8, values, p8, p4, modes, ridge_indices))
        self.assertLessEqual(float(np.sum(ridge_error * ridge_error)), float(np.sum(initial_error * initial_error)))
        self.assertTrue(np.isfinite(ordinary_error).all())
        for invalid in (-1., np.inf, np.nan):
            with self.assertRaises(ValueError):
                optimize(weights, error_p8, values, p8, p4, modes, n=1, ridge=invalid)

    def test_no_p4_rows_and_zero_exceptions(self):
        weights = np.ones((2, 2), dtype=np.float32) / 2
        error_p8 = np.ones((2, 3), dtype=np.float32)
        values = np.zeros((2, 3), dtype=np.float16)
        p8 = np.ones((2, 3), dtype=np.float16)
        p4 = np.full((2, 3), 9, dtype=np.float16)
        modes = np.array([0, 2], dtype=np.int8)
        indices, error = optimize(weights, error_p8, values, p8, p4, modes, n=2)
        np.testing.assert_array_equal(indices, np.zeros((2, 2), dtype=np.int32))
        # P8 row contributes no adjustment; exact row replaces P8 V with zero.
        np.testing.assert_allclose(error, .5)

        empty_indices, unchanged = optimize(weights, error_p8, values, p8, p4,
                                            np.array([1, 1], dtype=np.int8), n=0)
        self.assertEqual(empty_indices.shape, (2, 0))
        np.testing.assert_allclose(unchanged, 9.)


if __name__ == "__main__":
    unittest.main()
