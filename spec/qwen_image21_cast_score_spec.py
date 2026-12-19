"""Synthetic checks for the cast-shadow scorer."""
import importlib.util
from pathlib import Path
import unittest

import numpy as np

SPEC = importlib.util.spec_from_file_location(
    "cast_score", Path(__file__).resolve().parents[1] / "scripts/qwen_image21_cast_score.py")
SCORE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(SCORE)


def fixture():
    shape = (80, 100)
    receiver = np.ones(shape, dtype=bool)
    shadows = []
    for x in (15, 60):
        mask = np.zeros(shape)
        mask[25:45, x:x + 20] = 1
        shadows.append(mask)
    clean = np.full((*shape, 3), 0.8)
    lit = [clean - 0.2 * s[..., None] for s in shadows]
    return {pos: {"clean": clean.copy(), "lit": lit[i].copy(),
                  "pred": lit[i].copy(), "receiver": receiver.copy(),
                  "shadow": shadows[i].copy()}
            for i, pos in enumerate(("a", "b"))}


class CastScoreTests(unittest.TestCase):
    def test_correct(self):
        result = SCORE.score_pair(fixture(), "pred")
        self.assertTrue(result["pass"])
        self.assertAlmostEqual(result["displacement_error_px"], 0)
        self.assertAlmostEqual(result["poses"]["a"]["soft_iou"], 1)

    def test_no_change(self):
        poses = fixture()
        for p in poses.values():
            p["pred"] = p["clean"]
        result = SCORE.score_pair(poses, "pred")
        self.assertFalse(result["pass"])
        self.assertIsNone(result["poses"]["a"]["center"])

    def test_stale_and_reversed(self):
        poses = fixture()
        poses["a"]["pred"] = poses["b"]["lit"]
        poses["b"]["pred"] = poses["a"]["lit"]
        result = SCORE.score_pair(poses, "pred")
        self.assertFalse(result["pass"])
        self.assertFalse(result["checks"]["direction"])
        self.assertFalse(result["poses"]["a"]["checks"]["old_clears"])
        poses["a"]["pred"] = poses["b"]["lit"]
        poses["b"]["pred"] = poses["b"]["lit"]
        self.assertFalse(SCORE.score_pair(poses, "pred")["pass"])

    def test_uniform_darkening(self):
        poses = fixture()
        for p in poses.values():
            p["pred"] = p["clean"] - 0.2
        result = SCORE.score_pair(poses, "pred")
        self.assertFalse(result["pass"])
        self.assertFalse(result["poses"]["a"]["checks"]["reliable"])
        self.assertFalse(result["poses"]["a"]["checks"]["outside"])

    def test_collateral_change(self):
        poses = fixture()
        poses["a"]["pred"][:10] -= 0.5
        self.assertFalse(SCORE.score_pair(poses, "pred")["poses"]["a"]["checks"]["outside"])


if __name__ == "__main__":
    unittest.main()
