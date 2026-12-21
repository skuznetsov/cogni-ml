import unittest
import numpy as np
from qwen4_drag_mechanisms import make_mechanism


class KinSpec(unittest.TestCase):
    def test_held_out_geometry(self):
        for category in ("seesaw", "slider", "two_link_arm"):
            scene = make_mechanism(category, 0)
            self.assertEqual(scene["joints"].shape, (3, 2))
            self.assertTrue(np.isfinite(scene["joints"]).all())
            if category == "slider":
                a, b, c = scene["joints"]
                self.assertLess(
                    np.linalg.norm(a - c)
                    + np.linalg.norm(c - b)
                    - np.linalg.norm(a - b),
                    1e-3,
                )

    def test_rail_sign_and_idle(self):
        from qwen4_drag_kin import joint_targets, decode_joints

        joints = np.array([[[87, 167], [407, 327], [199, 223]]], np.float32)
        heat = joint_targets(joints)[0]
        np.testing.assert_allclose(
            heat[1:3], joint_targets(joints[:, [1, 0, 2]])[0, 1:3], atol=1e-6
        )
        out = decode_joints(2, heat)
        self.assertLess(
            min(np.linalg.norm(out[:2] - a) for a in (joints[0, :2], joints[0, 1::-1])),
            1,
        )
        np.testing.assert_allclose(out[2], joints[0, 2], atol=1)
        self.assertTrue(np.isfinite(decode_joints(2, np.zeros_like(heat))).all())

    def test_axis_is_unoriented_and_collapsed_is_not_success(self):
        from qwen4_drag_kin_eval import axis_error

        a = np.array([[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]])
        b = np.array([[-1.0, 0.0], [0.0, 0.0], [1.0, 1.0]])
        np.testing.assert_allclose(axis_error(a, b), [0, 90, 45], atol=0.001)

    def test_click_cache_and_graph_ablation(self):
        import torch
        from qwen4_drag_kin import JointGraph, BoundDrag

        torch.manual_seed(12)
        net = JointGraph().eval()
        x = torch.randn((1, 56, 32, 32))
        p = torch.tensor([[103.5, 247.5]])
        with torch.inference_mode():
            cache = net.encode(x)
            y = net.click(cache, p)
            control = net.click(cache, p, "self")
            self.assertFalse(torch.equal(control[0], y[0]))
            changed = (cache[0], -cache[1], cache[2])
            self.assertFalse(torch.equal(net.click(changed, p)[1], y[1]))
            self.assertTrue(torch.equal(net.click(changed, p, "self")[1], control[1]))
            drag = BoundDrag(y, p)
            before = drag.move([2, 5])
            drag.move([-1, 80])
            np.testing.assert_array_equal(before, drag.move([2, 5]))
            np.testing.assert_array_equal(drag.move([0, 0]), 0)
            with self.assertRaises(ValueError):
                net.click(cache, p, "other")

    def test_hinge_and_arm_landmark_channels(self):
        from qwen4_drag_kin import joint_targets, decode_joints

        joints = np.array([[[65.0, 180.0], [170.0, 92.0], [282.0, 279.0]]], np.float32)
        heat = joint_targets(joints)[0]
        np.testing.assert_allclose(decode_joints(1, heat)[0], joints[0, 0], atol=0.1)
        np.testing.assert_allclose(decode_joints(3, heat), joints[0], atol=0.1)
        np.testing.assert_array_equal(decode_joints(0, heat), 0)

    def test_crowded_clicks_select_mobile_cells(self):
        from qwen4_drag_kin_scenes import crowded

        for k in range(4):
            for i in range(3):
                case = crowded(k, i, "val")
                x, y = (case["point"] // 16).astype(int).T
                np.testing.assert_array_equal(
                    case["part_ids"][y, x], 2 if k == 3 else 1
                )
