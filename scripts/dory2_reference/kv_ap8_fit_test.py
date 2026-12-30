"""CPU tests and real K/V quality diagnostics for the AP8 moment fitter."""

from __future__ import annotations

import time
import unittest
import os
from pathlib import Path

import numpy as np

from kv_ap8_fit import fit, reconstruct
from kv_value_codec import _P8_LUT


CAPTURE_ROOT = Path(os.environ["DORY2_KV_CAPTURE"]) if os.environ.get("DORY2_KV_CAPTURE") else None
FIXTURE = CAPTURE_ROOT / "slot2.kv" if CAPTURE_ROOT is not None else None
ROWS = 3072


def _reference(values: np.ndarray, n: int) -> float:
    """Rebuild the unit-scale Gaussian control using FP16 moments and exact top-n errors."""
    source = values.astype(np.float32)
    mean64 = values.astype(np.float64).mean(axis=1)
    delta64 = values.astype(np.float64) - mean64[:, None]
    sigma64 = np.sqrt(np.mean(delta64 * delta64, axis=1))
    moments = np.stack((mean64, sigma64), axis=1).astype(np.float16)
    means = moments[:, 0].astype(np.float32)
    sigmas = moments[:, 1].astype(np.float32)
    centered = source - means[:, None]
    normalized = np.divide(centered, sigmas[:, None], out=np.zeros_like(source),
                           where=sigmas[:, None] != 0)
    boundaries = (_P8_LUT[:128][:-1] + _P8_LUT[:128][1:]) * np.float32(0.5)
    positive = np.searchsorted(boundaries, np.abs(normalized), side="left").clip(0, 127)
    codes = np.where(centered < 0, 255 - positive, positive).astype(np.uint8)
    decoded = reconstruct(codes, moments)
    errors = np.abs(source - decoded)
    if n:
        exact = np.argpartition(errors, 128 - n, axis=1)[:, -n:]
        exact.sort(axis=1)
        errors[np.arange(len(errors))[:, None], exact] = 0
    return float(np.sqrt(np.mean(errors * errors)))


class KVAP8FitTests(unittest.TestCase):
    def test_shapes_moments_and_exact_sorted_exceptions(self):
        rng = np.random.default_rng(8512)
        values = rng.normal(0, 1.3, (19, 128)).astype(np.float16)
        values[::3, 7] += np.float16(4.5)
        got = fit(values, counts=(2, 4))
        self.assertEqual(set(got), {2, 4})
        for count, (codes, moments, indices) in got.items():
            self.assertEqual(codes.shape, values.shape)
            self.assertEqual(codes.dtype, np.uint8)
            self.assertEqual(moments.shape, (len(values), 2))
            self.assertEqual(moments.dtype, np.float16)
            self.assertEqual(indices.shape, (len(values), count))
            self.assertEqual(indices.dtype, np.uint8)
            for row in indices:
                self.assertTrue(np.all(row[:-1] < row[1:]))
            decoded = reconstruct(codes, moments)
            np.testing.assert_array_equal(decoded.dtype, np.dtype(np.float16))

    def test_strided_input_matches_contiguous_input(self):
        rng = np.random.default_rng(91)
        storage = rng.normal(size=(7, 256)).astype(np.float16)
        strided = storage[:, ::2]
        self.assertFalse(strided.flags.c_contiguous)
        contiguous = np.ascontiguousarray(strided)
        left = fit(strided, counts=(2, 4))
        right = fit(contiguous, counts=(2, 4))
        for count in left:
            for actual, expected in zip(left[count], right[count]):
                np.testing.assert_array_equal(actual, expected)

    def test_rejects_nonfinite_or_wrong_width_input(self):
        with self.assertRaises(ValueError):
            fit(np.zeros((2, 127), dtype=np.float16))
        bad = np.zeros((2, 128), dtype=np.float16)
        bad[0, 0] = np.inf
        with self.assertRaises(ValueError):
            fit(bad)

    def test_extreme_finite_fp16_stays_decodable_with_exact_exceptions(self):
        values = np.zeros((5, 128), dtype=np.float16)
        values[0, :] = np.float16(65504)
        values[1, ::2] = np.float16(65504)
        values[1, 1::2] = np.float16(-65504)
        values[2, :5] = np.float16(65504)
        values[3, -5:] = np.float16(-65504)
        values[4] = np.nextafter(np.float16(0), np.float16(1))
        for codes, moments, indices in fit(values, counts=(2, 4)).values():
            decoded = reconstruct(codes, moments)
            self.assertTrue(np.isfinite(decoded).all())
            self.assertTrue(np.isfinite(moments).all())
            self.assertTrue(np.all(indices[:, :-1] < indices[:, 1:]))

    @unittest.skipUnless(FIXTURE is not None and FIXTURE.is_file(),
                         "set DORY2_KV_CAPTURE to a directory containing slot2.kv")
    def test_real_kv_quality_against_unit_scale(self):
        raw = np.fromfile(FIXTURE, dtype="<f2").reshape(4096, 2, 8, 128)[:ROWS]
        for kind, values in (("K", raw[:, 0].reshape(-1, 128)),
                             ("V", raw[:, 1].reshape(-1, 128))):
            started = time.perf_counter()
            candidate = fit(values, counts=(2, 4))
            elapsed = time.perf_counter() - started
            for count in (2, 4):
                codes, moments, indices = candidate[count]
                baseline_rmse = _reference(values, count)
                decoded = reconstruct(codes, moments).astype(np.float32)
                error = np.abs(values.astype(np.float32) - decoded)
                error[np.arange(len(values))[:, None], indices] = 0
                rmse = float(np.sqrt(np.mean(error * error)))
                print(f"real {kind} n={count}: unit_scale_rmse={baseline_rmse:.8g} "
                      f"fitted_rmse={rmse:.8g} reduction={1-rmse/baseline_rmse:.2%}")
                self.assertLess(rmse, baseline_rmse)
            print(f"real {kind}: vectors={len(values)} fit_seconds={elapsed:.3f} "
                  f"vectors_per_second={len(values)/elapsed:.0f}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
