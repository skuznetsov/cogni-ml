"""Synthetic falsifiers for the saved transplant audit."""

import unittest

import numpy as np

from scene_pivot_split_audit import check_patch, expected_patch, same_bytes, signed_step


class SplitAuditSpec(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(38)
        self.recipient = rng.normal(size=(2, 6, 128)).astype("<f4")
        self.donor = rng.normal(size=(2, 6, 128)).astype("<f4")
        self.target = 0.37 * np.linalg.norm(signed_step(self.recipient, self.donor))

    def test_reciprocal_signed_steps_and_rounding(self):
        step = signed_step(self.recipient, self.donor)
        np.testing.assert_array_equal(step, -signed_step(self.donor, self.recipient))
        patch = expected_patch(self.recipient, self.donor, self.target)
        self.assertLess(
            check_patch(self.recipient, self.donor, patch, self.target), 1e-5
        )
        delta = patch.astype(float) - self.recipient
        self.assertGreater(np.sum((delta[0] - delta[1]) * step), 0)

    def test_wrong_sign_and_wrong_scale_are_rejected(self):
        patch = expected_patch(self.recipient, self.donor, self.target)
        for wrong in (
            patch[::-1],
            expected_patch(self.recipient, self.donor, self.target * 0.5),
        ):
            with self.assertRaises(ValueError):
                check_patch(self.recipient, self.donor, wrong, self.target)

    def test_degenerate_and_nonfinite_are_rejected(self):
        with self.assertRaises(ValueError):
            expected_patch(self.recipient, self.recipient, self.target)
        self.donor[0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            signed_step(self.recipient, self.donor)

    def test_signed_zero_is_a_prefix_change(self):
        a = np.zeros((2, 8), "<f4")
        b = a.copy()
        b[0, 0] = -0.0
        self.assertFalse(same_bytes(a, b))


if __name__ == "__main__":
    unittest.main()
