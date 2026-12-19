"""Synthetic controls for the two-receiver scene scorer."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

SPEC = importlib.util.spec_from_file_location(
    "scene_score", Path(__file__).resolve().parents[1] / "scripts/qwen_image21_scene_score.py")
S = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(S)


def fixture(shift=0):
    y, x = np.indices((192, 192))
    ball = np.clip(18.5 - np.hypot(x - (52 + shift), y - 70), 0, 1)
    slab = ((x >= 85) & (x < 166) & (y >= 28) & (y < 158))
    shadow = np.clip(13 - np.hypot(x - (104 + shift), y - 82), 0, 1)
    mask = np.stack((shadow * slab, shadow * ~slab, ball), axis=-1)
    clear = np.full((192, 192, 3), 0.75)
    clear[slab] = [0.6, 0.7, 0.65]
    clear = clear * (1-ball[..., None]) + np.array([0.9, 0.18, 0.12]) * ball[..., None]
    ref = clear * (1 - 0.55 * shadow[..., None] * (1-ball[..., None]))
    return clear, ref, mask


class SceneScoreTests(unittest.TestCase):
    def test_reference_and_missing_shadow(self):
        clear, ref, mask = fixture()
        score, centers = S.score_pose(clear, ref, ref, mask)
        self.assertEqual(score["frame_rgb_mae"], 0)
        self.assertLess(score["ball"]["center_error_px"], 1)
        self.assertTrue(score["surfaces"]["slab"]["eligible"])
        self.assertIsNotNone(centers["slab"])
        missing, centers = S.score_pose(clear, ref, clear, mask)
        self.assertIsNone(centers["slab"])
        self.assertEqual(missing["surfaces"]["slab"]["soft_iou"], 0)
        self.assertGreater(missing["frame_rgb_mae"], 0)

    def test_receiver_incidence_and_stale(self):
        clear, ref, mask = fixture(-14)
        other_clear, other_ref, _ = fixture(14)
        score, _ = S.score_pose(clear, ref, other_ref, mask)
        good, _ = S.score_pose(clear, ref, ref, mask)
        self.assertTrue(good["surfaces"]["table"]["eligible"])
        self.assertLess(score["surfaces"]["table"]["soft_iou"],
                        good["surfaces"]["table"]["soft_iou"])
        self.assertGreater(score["ball"]["center_error_px"], 10)
        self.assertGreater(score["surfaces"]["table"]["clear_rgb_mae"], 0)

    def test_absent_and_uniform_darkening(self):
        clear, ref, mask = fixture()
        mask[..., 1] = 0
        bad, _ = S.score_pose(clear, ref, np.maximum(clear - 0.2, 0), mask)
        table = bad["surfaces"]["table"]
        self.assertFalse(table["eligible"])
        self.assertGreater(table["candidate_incidence_fraction"],
                           table["reference_incidence_fraction"])
        self.assertGreater(table["clear_rgb_mae"], 0)

    def test_manifest_and_controls(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "png/qwen").mkdir(parents=True)
            (root / "masks").mkdir()
            rows = []
            for key, shift in (("a", -14), ("b", 14)):
                clear, ref, mask = fixture(shift)
                rows.append({"key": key, "split": "test", "x": shift,
                             "y": 0, "z": 0, "azimuth": 0, "elevation": 0})
                for suffix, arr in (("", ref), ("_clear", clear), ("_pred", ref)):
                    Image.fromarray(np.uint8(np.clip(arr * 255 + 0.5, 0, 255))).save(
                        root / "png/qwen" / f"{key}{suffix}.png")
                Image.fromarray(np.uint8(mask * 255 + 0.5)).save(root / "masks" / f"{key}.png")
            (root / "rows.json").write_text(json.dumps(rows))
            result = S.run(root, "qwen")
            self.assertEqual(result["pooled"]["pred"]["frame_rgb_mae"]["mean"], 0)
            self.assertGreater(result["pooled"]["stale"]["frame_rgb_mae"]["mean"], 0)
            self.assertEqual(result["pooled"]["no_shadow"]["surfaces"]["slab"]["soft_iou"]["mean"], 0)
            self.assertIsNotNone(result["pairs"][0]["methods"]["pred"]["slab"]["error_px"])


if __name__ == "__main__":
    unittest.main()
