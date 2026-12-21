"""Contract and geometric falsifiers for held-out mechanisms."""

import unittest

import numpy as np

import qwen4_drag_mechanisms as mechanisms
from qwen4_drag_scenes import _XY


class DragMechanismsSpec(unittest.TestCase):
    def test_contract_and_determinism(self):
        for category in mechanisms.MECHANISMS:
            for index in range(8):
                with self.subTest(category=category, index=index):
                    a = mechanisms.make_mechanism(category, index)
                    b = mechanisms.make_mechanism(category, index)
                    for key in a:
                        np.testing.assert_equal(a[key], b[key])
                    self.assertEqual(a["image"].shape, (512, 512, 3))
                    self.assertEqual(a["image"].dtype, np.uint8)
                    self.assertEqual(a["point"].shape, (4, 2))
                    self.assertEqual(a["drag"].shape, (4, 2))
                    self.assertEqual(a["flow"].shape, (4, 32, 32, 2))
                    for key in ("point", "drag", "flow"):
                        self.assertEqual(a[key].dtype, np.float32)
                    self.assertEqual(a["part_ids"].shape, (32, 32))
                    np.testing.assert_array_equal(a["object_mask"], a["part_ids"] != 0)
                    np.testing.assert_array_equal(a["anchor_mask"], a["part_ids"] == 20)
                    self.assertTrue(a["anchor_mask"].any())
                    self.assertTrue(np.isfinite(a["flow"]).all())
                    self.assertTrue(np.all(a["flow"][:, ~a["object_mask"]] == 0))
                    self.assertTrue(np.all(a["flow"][:, a["anchor_mask"]] == 0))
                    self.assertTrue(
                        np.all(np.linalg.norm(a["flow"].reshape(4, -1), axis=1) > 1)
                    )
                    np.testing.assert_array_equal(a["point"][0], a["point"][1])
                    np.testing.assert_array_equal(a["point"][2], a["point"][3])
                    self.assertGreater(np.linalg.norm(a["point"][0] - a["point"][2]), 0)
                    self.assertFalse(np.allclose(a["flow"][0], a["flow"][1]))
                    for x, y in a["point"]:
                        row, col = np.rint((np.array([y, x]) - 7.5) / 16).astype(int)
                        self.assertEqual(
                            a["part_ids"][row, col],
                            2 if category == "two_link_arm" else 1,
                        )

    def test_slider_moves_parallel_to_fixed_rail(self):
        for index in range(8):
            scene = mechanisms.make_mechanism("slider", index)
            rail = _XY[scene["anchor_mask"]]
            _, _, vh = np.linalg.svd(rail - rail.mean(axis=0), full_matrices=False)
            axis = vh[0]
            shifts = scene["flow"][:, scene["part_ids"] == 1]
            np.testing.assert_allclose(
                shifts, np.broadcast_to(shifts[:, :1], shifts.shape)
            )
            cross = shifts[..., 0] * axis[1] - shifts[..., 1] * axis[0]
            self.assertLess(np.max(np.abs(cross)), 2.0)

    def test_two_link_ik_lengths_reach_and_initial_branch(self):
        joints = np.array([[0.0, 0.0], [3.0, 4.0], [8.0, 4.0]])
        for target in ([8.0, 4.0], [4.0, 3.0], [100.0, 0.0], [0.0, 0.0]):
            moved = mechanisms._solve_two_link(joints, target)
            np.testing.assert_allclose(moved[0], joints[0])
            np.testing.assert_allclose(
                np.linalg.norm(np.diff(moved, axis=0), axis=1), [5.0, 5.0], atol=1e-7
            )
            self.assertLessEqual(np.linalg.norm(moved[-1]), 10.0 + 1e-7)
        np.testing.assert_allclose(
            mechanisms._solve_two_link(joints, joints[-1]), joints, atol=1e-7
        )
        np.testing.assert_allclose(
            mechanisms._solve_two_link(joints, [100.0, 0.0])[-1], [10.0, 0.0]
        )

    def test_seesaw_opposite_sides(self):
        for index in range(8):
            scene = mechanisms.make_mechanism("seesaw", index)
            points = _XY[scene["part_ids"] == 1]
            motion = scene["flow"][0][scene["part_ids"] == 1]
            pivot = _XY[scene["anchor_mask"]].mean(axis=0)
            _, _, vh = np.linalg.svd(points - points.mean(axis=0), full_matrices=False)
            axis = vh[0]
            normal = np.array([-axis[1], axis[0]])
            side = (points - pivot) @ axis
            transverse = motion @ normal
            self.assertLess(
                np.mean(transverse[side > 55]) * np.mean(transverse[side < -55]), 0
            )

    def test_invalid_inputs(self):
        for args in (("unknown", 0), ("slider", -1)):
            with self.assertRaises(ValueError):
                mechanisms.make_mechanism(*args)


if __name__ == "__main__":
    unittest.main()
