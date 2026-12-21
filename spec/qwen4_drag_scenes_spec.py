"""Contract and geometry checks for procedural drag scenes."""

import unittest

import numpy as np
import qwen4_drag_scenes as scenes


class DragScenesSpec(unittest.TestCase):
    def test_contract_and_determinism(self):
        for category in scenes.CATEGORIES:
            with self.subTest(category=category):
                a = scenes.make_scene(category, "train", 1)
                b = scenes.make_scene(category, "train", 1)
                for key in (
                    "image",
                    "point",
                    "drag",
                    "flow",
                    "object_mask",
                    "anchor_mask",
                ):
                    np.testing.assert_array_equal(a[key], b[key])
                self.assertEqual(a["image"].shape, (512, 512, 3))
                self.assertEqual(a["image"].dtype, np.uint8)
                self.assertEqual(a["flow"].shape, (4, 32, 32, 2))
                self.assertEqual(a["flow"].dtype, np.float32)
                self.assertEqual(a["point"].shape, (4, 2))
                self.assertEqual(a["drag"].shape, (4, 2))
                self.assertTrue(np.isfinite(a["flow"]).all())
                self.assertTrue(np.all(a["anchor_mask"] <= a["object_mask"]))
                self.assertTrue(np.all(a["flow"][:, ~a["object_mask"]] == 0))
                self.assertTrue(np.all(a["flow"][:, a["anchor_mask"]] == 0))
                np.testing.assert_array_equal(a["point"][0], a["point"][1])
                np.testing.assert_array_equal(a["point"][2], a["point"][3])
                if category != "chain":
                    self.assertGreater(np.linalg.norm(a["point"][0] - a["point"][2]), 0)
                self.assertFalse(np.allclose(a["drag"][0], a["drag"][1]))
                self.assertTrue(np.all((np.linalg.norm(a["drag"], axis=-1) >= 40)))
                self.assertTrue(np.all((np.linalg.norm(a["drag"], axis=-1) <= 80)))
                for point in a["point"]:
                    col, row = ((point - 7.5) / 16).astype(int)
                    self.assertTrue(a["object_mask"][row, col])
                    self.assertFalse(a["anchor_mask"][row, col])

    def test_template_holdout(self):
        for category in scenes.CATEGORIES:
            with self.subTest(category=category):
                names = {
                    split: {
                        scenes.make_scene(category, split, i, 1)["template"]
                        for i in range(3)
                    }
                    for split in ("train", "val", "test")
                }
                self.assertEqual(names["train"], names["val"])
                self.assertFalse(names["train"] & names["test"])

    def test_rigid_translation_and_controls(self):
        scene = scenes.make_scene("rigid", "test", 2)
        for flow, drag in zip(scene["flow"], scene["drag"]):
            expected = np.broadcast_to(drag, flow[scene["object_mask"]].shape)
            np.testing.assert_allclose(flow[scene["object_mask"]], expected)
        for category in ("hinge", "chain", "cloth"):
            for index in range(3):
                scene = scenes.make_scene(category, "test", index)
                self.assertTrue(scene["anchor_mask"].any())
                self.assertGreater(np.linalg.norm(scene["flow"][0]), 1)
                self.assertFalse(np.allclose(scene["flow"][0], scene["flow"][1]))

    def test_fabrik_preserves_link_lengths_and_root(self):
        joints = np.array([[0.0, 0.0], [40.0, 15.0], [75.0, -5.0], [110.0, 10.0]])
        for target in (np.array([80.0, 30.0]), np.array([300.0, 10.0])):
            moved = scenes._fabrik(joints, target)
            np.testing.assert_allclose(moved[0], joints[0])
            np.testing.assert_allclose(
                np.linalg.norm(np.diff(moved, axis=0), axis=1),
                np.linalg.norm(np.diff(joints, axis=0), axis=1),
            )

    def test_invalid_arguments(self):
        for args in (
            ("unknown", "train", 0),
            ("rigid", "bad", 0),
            ("rigid", "train", -1),
            ("rigid", "train", 0, 0),
        ):
            with self.assertRaises(ValueError):
                scenes.make_scene(*args)


if __name__ == "__main__":
    unittest.main()
