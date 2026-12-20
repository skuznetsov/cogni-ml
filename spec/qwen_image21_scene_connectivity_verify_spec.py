import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from qwen_image21_scene_connectivity_verify import (
    classify,
    inspect_native,
    motion,
    paired_elbows,
)


class ConnectivityVerifySpec(unittest.TestCase):
    def setUp(self):
        self.rig = dict(
            palm=[140, 90],
            elbow=[115, 90],
            shoulder=[85, 80],
            body=[70, 135],
            angle=0.7,
            target=[134.12, 106.11],
        )
        self.label = dict(
            body=[70, 135],
            arms=[dict(palm=[140, 90], elbow=[115, 90], shoulder=[85, 80], clear=True)],
        )

    def test_elbow_comparison_includes_bad_hinges_but_not_different_hands(self):
        variant = dict(self.rig, elbow=[80, 90])
        data = {"view": {"qwen": {"feature": self.rig, "feature-cut": variant}}}

        def result():
            return paired_elbows(data, {"view": self.label}, "qwen", False)

        self.assertEqual(result()["cut_worse"], 1)
        self.assertEqual(result()["cut_median_px"], 35)
        variant["palm"] = [128, 90]
        self.assertEqual(result()["count"], 0)

    def test_same_arm_required(self):
        label = dict(
            body=[70, 135],
            arms=[
                dict(palm=[140, 90], elbow=[20, 20], shoulder=[20, 20], clear=True),
                dict(palm=[20, 20], elbow=[115, 90], shoulder=[85, 80], clear=True),
            ],
        )
        self.assertFalse(classify(self.rig, label)["clear"])
        label["arms"].append(dict(self.label["arms"][0], clear=False))
        self.assertTrue(classify(self.rig, label)["match"])
        self.assertFalse(classify(self.rig, label)["clear"])

    def test_motion_rejects_stationary_and_textureless(self):
        rng = np.random.default_rng(4)
        image = rng.integers(0, 256, (192, 192, 3), dtype=np.uint8)
        self.assertFalse(motion(image, image, self.rig)["ok"])
        blank = np.zeros_like(image)
        self.assertFalse(motion(blank, blank, self.rig)["ok"])
        # OpenCV positive degrees rotate counterclockwise in image coordinates.
        matrix = cv2.getRotationMatrix2D(
            tuple(self.rig["elbow"]), -np.degrees(self.rig["angle"]), 1
        )
        bent = cv2.warpAffine(image, matrix, (192, 192))
        self.assertTrue(motion(image, bent, self.rig)["ok"])

    def test_pins_exterior_alpha_and_abstention(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "qwen").mkdir()
            (root / "maps" / "qwen").mkdir(parents=True)
            y, x = np.indices((192, 192), dtype=np.float32)
            coords = np.stack([x, y], axis=2)
            coords[100:110, 125:150, 0] += 1
            coords.astype("<f4").tofile(root / "maps/qwen/test.f32")
            original = np.zeros((192, 192, 4), dtype=np.uint8)

            def save(bent):
                Image.fromarray(original).save(root / "qwen/test-rest.png")
                Image.fromarray(bent).save(root / "qwen/test-bent.png")

            bent = original.copy()
            bent[135, 70, 3] = 255
            bent[10, 10, 3] = 255
            save(bent)
            result = inspect_native(root, "qwen", "test", self.rig, self.label)
            self.assertEqual(result["pinned_changes"], 1)
            self.assertEqual(result["exterior_changes"], 2)
            self.assertFalse(result["ok"])
            wrong_target = inspect_native(
                root, "qwen", "test", dict(self.rig, target=[140, 90]), self.label
            )
            self.assertGreater(wrong_target["target_error_px"], 1.5)
            unknown = inspect_native(
                root, "qwen", "test", self.rig, dict(self.label, body=None)
            )
            self.assertFalse(unknown["body_known"])
            self.assertEqual(unknown["exterior_changes"], 2)
            self.assertFalse(unknown["ok"])
            self.assertFalse(
                inspect_native(root, "qwen", "test", None, self.label)["ok"]
            )
            save(original)
            self.assertFalse(
                inspect_native(root, "qwen", "test", None, self.label)["ok"]
            )
            np.stack([x, y], axis=2).astype("<f4").tofile(root / "maps/qwen/test.f32")
            self.assertTrue(
                inspect_native(root, "qwen", "test", None, self.label)["ok"]
            )
            self.assertFalse(
                inspect_native(root, "qwen", "test", self.rig, self.label)["ok"]
            )


if __name__ == "__main__":
    unittest.main()
