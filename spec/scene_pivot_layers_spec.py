"""Falsifiers for center reads, selection leakage, and signed response transplantation."""

import unittest
from pathlib import Path
import tempfile

import numpy as np

from scene_pivot_challenge import fixed_effect
from scene_pivot_trace import activations, center_rows, pack, transplant
from scene_pivot_layers import profile, select, swap_metrics, to_center


class PivotLayerSpec(unittest.TestCase):
    def test_native_row_layout(self):
        rng = np.random.default_rng(515)
        for size, ch in ((32, 64), (64, 32)):
            z = rng.normal(size=(size, size, ch)).astype("<f4")
            mask = rng.uniform(size=z.shape[:2]) < 0.1
            selected = center_rows(mask)
            raw = z if size == 32 else pack(z)
            subset = raw.reshape(1024, -1)[selected]
            np.testing.assert_array_equal(to_center(subset[None], mask)[0], z[mask])
            self.assertEqual(selected, sorted(set(selected)))
        for invalid in (
            np.zeros((32, 32), bool),
            np.ones((2, 2), bool),
            np.ones((32, 32), np.uint8),
        ):
            with self.assertRaises(ValueError):
                center_rows(invalid)

    def test_bad_trace_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "incomplete"
            p.write_bytes(bytes(8))
            with self.assertRaises(ValueError):
                activations(p, "qwen", [0])

    def test_signed_swap_is_not_copying_the_donor(self):
        rng = np.random.default_rng(54)
        a, b = rng.normal(size=(2, 2, 5, 4096)).astype("<f4")
        moved = transplant(a, b)
        self.assertEqual(transplant(a, a).tobytes(), a.tobytes())
        np.testing.assert_allclose(
            moved.astype(float).mean(0), a.astype(float).mean(0), atol=2e-7
        )
        np.testing.assert_allclose(
            np.diff(moved.astype(float), axis=0),
            np.diff(b.astype(float), axis=0),
            atol=4e-7,
        )
        self.assertFalse(np.array_equal(moved, b))
        with self.assertRaises(ValueError):
            transplant(a, b[:1])
        with self.assertRaises(ValueError):
            transplant(a, b * np.nan)

    def test_selection_uses_only_localization_pairs(self):
        inc = np.array([1.1, -0.4, -1.4, 0.7, 0.01, -0.6])
        x = np.zeros((8, 2, 7))
        x[:4, 0, 1:] = inc.cumsum()
        x[4:, 1, 1:] = [100, 5000, 5000, 5000, 5000, 5000]
        self.assertEqual(select(x), dict(attn=1, ffn=1))
        x[4:] = 0
        self.assertEqual(select(x), dict(attn=1, ffn=1))
        with self.assertRaises(ValueError):
            select(x[:4])

    def test_direction_floor_and_null_input(self):
        mask = np.ones((1, 1), bool)
        basis = np.array([[[1.0, 0.0]]])
        t = {"near": basis, "far": -basis}
        gaps, _ = profile(np.array([0, 0.01, -1.0])[:, None, None] * basis, t, mask)
        np.testing.assert_allclose(gaps, [0, 0.2, -2])
        with self.assertRaises(ValueError):
            profile(basis * 0, t, mask)

    def test_fixed_projection_separates_direction_from_magnitude(self):
        axis = np.array([[1.0, 0.0]])
        change = np.array([[[3.0, 4.0]], [[0.0, 5.0]]])
        np.testing.assert_allclose(
            fixed_effect(change, axis, True, 5), [[-0.6, 1], [0, 1]]
        )
        np.testing.assert_allclose(
            fixed_effect(change, axis, False, 5), [[0.6, 1], [0, 1]]
        )
        with self.assertRaises(ValueError):
            fixed_effect(change, axis, False, 0)

    def test_donor_imitation_can_be_physically_wrong(self):
        m = swap_metrics([[-0.5, -0.8]], [[-0.8, -0.5]])
        self.assertEqual(m["closer"], 2)
        self.assertEqual(m["correct_shift"], 2)
        self.assertEqual(m["sign_changes"], 0)
        self.assertEqual(m["both_far"], 1)
        m = swap_metrics([[0.3, 0.9]], [[0.9, 0.3]])
        self.assertEqual(m["toward"], 2)
        self.assertEqual(m["correct_shift"], 0)
        m = swap_metrics([[0.2, -0.6]], [[-0.6, 0.2]])
        self.assertEqual(m["after"]["reverse"], 1)
        self.assertEqual(m["sign_changes"], 2)
        self.assertEqual(m["both_correct_shift"], 1)
        self.assertAlmostEqual(m["mean_signed"], 0.8)


if __name__ == "__main__":
    unittest.main()
