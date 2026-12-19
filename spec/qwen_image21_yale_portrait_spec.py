"""Synthetic controls for the fixed portrait measurements."""
import importlib.util
from pathlib import Path
import unittest

import numpy as np

spec = importlib.util.spec_from_file_location(
    "portrait", Path(__file__).resolve().parents[1] / "scripts/qwen_image21_yale_portrait.py")
portrait = importlib.util.module_from_spec(spec)
spec.loader.exec_module(portrait)


class PortraitDiagnosticsTest(unittest.TestCase):
    def setUp(self):
        self.rgba = np.full((512, 512, 4), 100, dtype=np.uint8)
        self.rgba[..., 3] = 255
        self.lum = np.full((512, 512), -4.0)
        self.definition = portrait.EYES["image_left"]
        self.lum[215:218, 214:217] = -2.0
        self.base = portrait.eye_score(self.rgba, self.lum, self.definition)

    def compare(self, lum, rgba=None):
        eye = portrait.eye_score(self.rgba if rgba is None else rgba, lum, self.definition)
        return portrait.compare_eye(eye, self.base)

    def test_unchanged_and_modest_exposure_pass(self):
        self.assertTrue(self.compare(self.lum)["passes"])
        self.assertTrue(self.compare(self.lum - 0.5)["passes"])

    def test_erased_peak_fails(self):
        erased = self.lum.copy()
        erased[215:218, 214:217] = -4
        result = self.compare(erased)
        self.assertFalse(result["checks"]["contrast_retained"])
        self.assertFalse(result["passes"])

    def test_uniform_darkening_fails_even_when_contrast_is_preserved(self):
        result = self.compare(self.lum - 1.5)
        self.assertTrue(result["checks"]["contrast_retained"])
        self.assertFalse(result["checks"]["core_brightness_retained"])

    def test_relocated_peak_fails(self):
        shifted = np.full_like(self.lum, -4)
        shifted[218:221, 220:223] = -2
        result = self.compare(shifted)
        self.assertFalse(result["checks"]["peak_location_stable"])
        self.assertFalse(result["passes"])

    def test_clipped_core_fails(self):
        clipped = self.rgba.copy()
        clipped[215:218, 214:217, :3] = 255
        self.assertFalse(self.compare(self.lum, clipped)["checks"]["clipping_not_increased"])

    def test_nose_detrending_removes_linear_horizontal_gradient(self):
        gradient = np.broadcast_to(np.arange(512) * 0.01, (512, 512))
        self.assertAlmostEqual(portrait.nose_score(gradient)["residual"], 0)

    def test_wall_metric_rejects_gradient_and_separates_sides(self):
        y, x = np.mgrid[:512, :512]
        gradient = -5.0 + x * 0.003 + y * 0.001
        score = portrait.wall_score(gradient)
        for side in ("image_left", "image_right"):
            self.assertAlmostEqual(score[side]["darkening_stops"], 0)
        gradient[150:290, 420:470] -= 1.0
        score = portrait.wall_score(gradient)
        self.assertAlmostEqual(score["image_right"]["darkening_stops"], 1.0)
        self.assertAlmostEqual(score["image_left"]["darkening_stops"], 0)
        self.assertGreater(score["image_right"]["shift_range"][0], 0.9)
        flipped = portrait.wall_score(gradient[:, ::-1])
        self.assertAlmostEqual(flipped["image_left"]["darkening_stops"], 1.0)
        self.assertAlmostEqual(flipped["image_right"]["darkening_stops"], 0)

    def test_both_eyes_are_scored_independently(self):
        frames = dict.fromkeys(("base", "reverse", "neutral", "opposite"), self.rgba)
        result = portrait.score_frames(frames)["frames"]
        self.assertEqual(set(result["base"]["eyes"]), {"image_left", "image_right"})
        self.assertFalse(result["base"]["eyes"]["image_left"]["vs_base"]["passes"])


if __name__ == "__main__":
    unittest.main()
