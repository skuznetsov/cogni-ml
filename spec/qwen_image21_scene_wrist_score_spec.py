"""Offline tests for wrist scoring and gallery assembly."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

import qwen_image21_scene_wrist_score as scorer


class WristScoreSpec(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.mask = np.zeros((256, 256), dtype=np.uint8)
        self.mask[80:160, 90:170] = 255
        self.source = np.full((256, 256, 4), 100, dtype=np.uint8)
        self.source[..., 3] = 255
        self.reference = self.source[..., :3].copy()
        self.raw = self.reference.copy()
        self.final = self.source.copy()
        self.row = dict(
            angle=45,
            steps=2,
            sigma=0.25,
            mode="clamp",
            source="source.png",
            roundtrip="roundtrip.png",
            raw="raw.png",
            final="final.png",
            mask="mask.png",
            denoise_ms=1234,
            decode_ms=200,
            active_tokens=20,
            evaluated_tokens=100,
        )
        self.save()

    def save(self):
        for name, data in (
            ("mask", self.mask),
            ("source", self.source),
            ("roundtrip", self.reference),
            ("raw", self.raw),
            ("final", self.final),
        ):
            Image.fromarray(data).save(self.root / f"{name}.png")

    def test_identical_control(self):
        for mode in ("clamp", "free", "crop"):
            result = scorer.score_row(self.root, {**self.row, "mode": mode})
            self.assertEqual(result["inside_mae"], 0)
            self.assertEqual(result["outside_mae"], 0)
            self.assertEqual(result["changed_outside"], 0)
            self.assertEqual(result["inner_highpass_change"], 0)
            self.assertEqual(result["edge_highpass_change"], 0)
            self.assertEqual(result["evaluated_tokens"], 100)

    def test_exact_latents_and_missing_matrix(self):
        m = np.array([True, False])
        ref = np.array([0, 0], dtype=np.float32)
        scorer.check_latent(np.array([7, 0], dtype=np.float32), ref, m)
        with self.assertRaisesRegex(ValueError, "outside support"):
            scorer.check_latent(np.array([7, -0.0], dtype=np.float32), ref, m)
        with self.assertRaisesRegex(ValueError, "72 unique"):
            scorer.check_matrix([self.row] * 72)

    def test_planted_defects(self):
        # A single alpha change outside support must count as one changed pixel.
        self.final[0, 0, 3] = 254
        # Raw changes are measured independently of the composited final.
        self.raw[110, 120] = 200
        self.raw[80, 100] = 200
        self.raw[10, 10] = 200
        self.save()
        result = scorer.score_row(self.root, self.row)
        self.assertEqual(result["changed_outside"], 1)
        self.assertAlmostEqual(result["inside_mae"], 200 / 6400)
        self.assertAlmostEqual(result["outside_mae"], 100 / (65536 - 6400))
        self.assertGreater(result["inner_highpass_change"], 0)
        self.assertGreater(result["edge_highpass_change"], 0)
        self.assertGreater(
            result["inner_raw_highpass"], result["inner_roundtrip_highpass"]
        )

    def test_invalid_inputs(self):
        for overrides in (
            {"mode": "unknown"},
            {"raw": "missing.png"},
            {"source": "../escape.png"},
            {"steps": 0},
            {"sigma": float("nan")},
            {"active_tokens": -1},
            {"evaluated_tokens": -1},
        ):
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                scorer.score_row(self.root, {**self.row, **overrides})
        Image.new("RGB", (256, 256)).save(self.root / "source.png")
        with self.assertRaises(ValueError):
            scorer.score_row(self.root, self.row)
        self.mask[:] = 0
        self.save()
        with self.assertRaises(ValueError):
            scorer.score_row(self.root, self.row)
        self.mask[:] = 255
        self.save()
        with self.assertRaises(ValueError):
            scorer.score_row(self.root, self.row)

    def test_assembly_and_bad_line(self):
        row = {**self.row, "extra": "</script><script>alert(1)</script>"}
        (self.root / "runs.jsonl").write_text(json.dumps(row) + "\n")
        script = Path(scorer.__file__)
        env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
        subprocess.run(
            [sys.executable, str(script), str(self.root)], check=True, env=env
        )
        report = json.loads((self.root / "score.json").read_text())
        self.assertEqual(report["rows"][0]["extra"], row["extra"])
        html = (self.root / "comparison.html").read_text()
        self.assertNotIn(row["extra"], html)
        self.assertIn("\\u003c/script", html)
        self.assertNotIn("/*REPORT*/null", html)
        (self.root / "runs.jsonl").write_text("{}\n")
        with self.assertRaisesRegex(ValueError, "line 1"):
            scorer.evaluate(self.root)

    def test_small_support_has_no_inner_region(self):
        self.mask[:] = 0
        self.mask[100, 100] = 255
        self.save()
        result = scorer.score_row(self.root, self.row)
        self.assertEqual(result["inner_pixels"], 0)
        self.assertIsNone(result["inner_highpass_change"])
        self.assertEqual(result["edge_pixels"], 1)


if __name__ == "__main__":
    unittest.main()
