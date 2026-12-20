"""Offline falsifiers for wrist image measurements."""

import json
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np
from PIL import Image

import qwen_image21_scene_draft_score as scorer


class DraftScoreSpec(unittest.TestCase):
    def setUp(self):
        self.pivot = [85, 100]
        self.pose = dict(
            pivot=self.pivot,
            palm=[105, 82],
            angle=20,
            shoulder=[40, 110],
            body=[30, 140],
        )
        self.mask = np.zeros((192, 192), np.uint8)
        poly = np.array(
            [
                [83, 97],
                [96, 74],
                [101, 59],
                [106, 58],
                [105, 76],
                [116, 56],
                [121, 58],
                [114, 79],
                [130, 64],
                [134, 67],
                [119, 87],
                [106, 96],
                [90, 104],
            ]
        )
        cv2.fillPoly(self.mask, [poly], 1)
        rng = np.random.default_rng(10)
        self.src = np.full((192, 192, 3), 25, np.uint8)
        self.src[self.mask > 0] = rng.integers(
            110, 230, (int(self.mask.sum()), 3), dtype=np.uint8
        )
        self.mask = self.mask > 0

    def rotated(self, angle):
        m = cv2.getRotationMatrix2D(tuple(self.pivot), angle, 1)
        return cv2.warpAffine(
            self.src, m, (192, 192), flags=cv2.INTER_LINEAR, borderValue=(25, 25, 25)
        )

    def test_signed_angle_and_null(self):
        for angle in (-20, 0, 20):
            with self.subTest(angle=angle):
                result = scorer.score(
                    self.src,
                    self.rotated(angle),
                    self.mask,
                    {**self.pose, "angle": angle},
                )
                self.assertIsNotNone(result["angle_deg"], result)
                self.assertLessEqual(abs(result["angle_deg"] - angle), 4)
        wrong = scorer.score(self.src, self.rotated(-20), self.mask, self.pose)
        self.assertGreater(wrong["angle_error_deg"], 25)
        null = scorer.score(self.src, self.src, self.mask, self.pose)
        self.assertGreater(null["angle_error_deg"], 12)

    def test_orientation_after_translation_is_not_a_placement_pass(self):
        target = self.rotated(20)
        moved = np.roll(target, (6, -4), axis=(0, 1))
        result = scorer.score(self.src, moved, self.mask, self.pose)
        self.assertLessEqual(result["free_error_deg"], 2)
        self.assertEqual(result["free_shift"], [-4, 6])
        y, x = np.where(self.mask)
        x, y = scorer.rotate_points(x, y, self.pivot, 20)
        edges = scorer.target_edges(target, moved, x, y)
        self.assertEqual(edges["translation"], [-4, 6])
        self.assertGreater(edges["registered_edges"], 0.99)
        self.assertLess(edges["placed_edges"], 0.8)

    def test_detail_loss_and_distant_damage(self):
        target = self.rotated(20)
        good = scorer.score(self.src, target, self.mask, self.pose)
        blurred = cv2.GaussianBlur(target, (11, 11), 3)
        bad = scorer.score(self.src, blurred, self.mask, self.pose)
        self.assertLess(bad["gradient_similarity"], good["gradient_similarity"])
        blank = np.full_like(target, 25)
        missing = scorer.score(self.src, blank, self.mask, self.pose)
        self.assertIsNone(missing["angle_deg"])
        self.assertLess(missing["contour_f1"], good["contour_f1"])
        damaged = target.copy()
        damaged[105:116, 35:46] = 255
        damaged[135:146, 25:36] = 255
        result = scorer.score(self.src, damaged, self.mask, self.pose)
        self.assertGreater(result["shoulder_mae"], 0)
        self.assertGreater(result["body_mae"], 0)
        self.assertGreater(result["outside_mae"], good["outside_mae"])

    def test_asset_matrix(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            pose = {**self.pose, "key": "a_p20", "id": "a", "split": "test"}
            (root / "poses.json").write_text(json.dumps([pose]))
            (root / "hand").mkdir()
            self.mask.astype(np.uint8).tofile(root / "hand/a.u8")
            for method in ("source", *scorer.METHODS):
                (root / method).mkdir()
                image = self.src if method == "source" else self.rotated(20)
                Image.fromarray(image).save(root / method / "a_p20.png")
            report = scorer.evaluate(root)
            self.assertEqual(report["target_validation"]["count"], 1)
            self.assertEqual(report["summary"]["ffn"]["count"], 1)
            controls = report["target_validation"]["controls"]
            self.assertEqual(controls["null"]["within_requested_5deg"], 0)
            self.assertEqual(controls["blur"]["lower_gradient_than_target"], 1)
            self.assertEqual(controls["missing"]["lower_gradient_than_target"], 1)
            (root / "poses.json").write_text(json.dumps([pose, pose]))
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                scorer.evaluate(root)


if __name__ == "__main__":
    unittest.main()
