"""Golden and adversarial checks for the planar drag solver."""

import unittest

import numpy as np

from qwen4_drag_kin_solver import solve
from qwen4_drag_mechanisms import _solve_two_link
from qwen4_drag_scenes import _XY, _rotate


class DragKinSolverSpec(unittest.TestCase):
    def setUp(self):
        self.joints = np.array([[50.0, 60.0], [110.0, 140.0], [210.0, 140.0]])
        self.weights = np.zeros((2, 32, 32))
        self.weights[0, 2:8, 3:9] = 1
        self.weights[1, 8:12, 10:15] = 1
        self.point = np.array([180.0, 140.0])

    def test_free_rail_hinge_golden(self):
        drag = np.array([20.0, 30.0])
        mobile = self.weights.sum(axis=0)[..., None]
        np.testing.assert_allclose(
            solve(0, self.joints, self.weights, self.point, drag), mobile * drag
        )
        rail = np.array([[0.0, 0.0], [10.0, 0.0], [8.0, 0.0]])
        np.testing.assert_allclose(
            solve(2, rail, self.weights, self.point, drag), mobile * [2.0, 0.0]
        )
        pivot = self.joints[0]
        before, after = self.point - pivot, self.point + drag - pivot
        theta = np.arctan2(np.cross(before, after), before @ after)
        expected = mobile * (_rotate(_XY - pivot, theta) - (_XY - pivot))
        np.testing.assert_allclose(
            solve(1, self.joints, self.weights, self.point, drag), expected, atol=2e-5
        )

    def test_arm_teacher_random_and_saturation(self):
        rng = np.random.default_rng(195)
        for i in range(150):
            joints = rng.normal(0, 60, (3, 2)) + rng.uniform(0, 400, (1, 2))
            drag = rng.normal(0, 120, 2)
            moved = _solve_two_link(joints, joints[2] + drag)
            expected = np.zeros((32, 32, 2))
            for k in range(2):
                old, new = joints[k + 1] - joints[k], moved[k + 1] - moved[k]
                theta = np.arctan2(new[1], new[0]) - np.arctan2(old[1], old[0])
                expected += self.weights[k, ..., None] * (
                    _rotate(_XY - joints[k], theta) + moved[k] - _XY
                )
            actual = solve(3, joints, self.weights, self.point, drag)
            self.assertEqual(actual.dtype, np.float32)
            np.testing.assert_allclose(actual, expected, atol=5e-5, err_msg=f"case {i}")

    def test_soft_mass_and_stationary_background(self):
        weights = self.weights * 0.3
        drag = [15.0, -7.0]
        for kind in range(4):
            full = solve(kind, self.joints, self.weights, self.point, drag)
            soft = solve(kind, self.joints, weights, self.point, drag)
            np.testing.assert_allclose(soft, full * 0.3, atol=1e-5)
            self.assertTrue(np.all(soft[self.weights.sum(axis=0) == 0] == 0))

    def test_idle_and_collapses(self):
        for kind in range(4):
            np.testing.assert_array_equal(
                solve(kind, self.joints, self.weights, self.point, [0.0, 0.0]), 0
            )
        collapsed = np.zeros((3, 2))
        for kind in (1, 2, 3):
            result = solve(kind, collapsed, self.weights, [0.0, 0.0], [1.0, 1.0])
            np.testing.assert_array_equal(result, 0)
        np.testing.assert_array_equal(
            solve(1, self.joints, self.weights, self.joints[0], [1.0, 0.0]), 0
        )
        np.testing.assert_array_equal(
            solve(
                1, self.joints, self.weights, self.point, self.joints[0] - self.point
            ),
            0,
        )

    def test_invalid_inputs(self):
        for kind in (-1, 4, 1.0, True):
            with self.assertRaises(ValueError):
                solve(kind, self.joints, self.weights, self.point, [1.0, 0.0])
        for args in (
            (self.joints[:2], self.weights, self.point, [1.0, 0.0]),
            (self.joints, self.weights[:, :1], self.point, [1.0, 0.0]),
            (self.joints, self.weights, [np.nan, 0.0], [1.0, 0.0]),
            (self.joints, self.weights, self.point, [np.inf, 0.0]),
            (self.joints, self.weights + 1, self.point, [1.0, 0.0]),
            (self.joints, -self.weights, self.point, [1.0, 0.0]),
        ):
            with self.assertRaises(ValueError):
                solve(0, *args)


if __name__ == "__main__":
    unittest.main()

    def test_rail_limits_have_no_direction_or_perpendicular_snap(self):
        rail = np.array([[8.0, 7.0], [111.0, 7.0], [125.0, 6.0]])
        for joints in (rail, rail[[1, 0, 2]]):
            np.testing.assert_array_equal(
                solve(2, joints, self.weights, self.point, [0.0, 5.0]), 0
            )
            np.testing.assert_array_equal(
                solve(2, joints, self.weights, self.point, [20.0, 5.0]), 0
            )
            np.testing.assert_array_equal(
                solve(2, joints, self.weights, self.point, [-3.0, 5.0]),
                self.weights.sum(0)[..., None] * [-3.0, 0.0],
            )
