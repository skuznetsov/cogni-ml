"""Synthetic CPU-only tests for the wrist student."""

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

import qwen_image21_scene_wrist_student as student


class WristStudentSpec(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        rng = np.random.default_rng(7)
        rows = []
        for angle in ("45", "90", "120"):
            folder = self.root / angle
            folder.mkdir()
            reference = rng.normal(size=student.SHAPE).astype("<f4")
            noise = rng.normal(size=student.SHAPE).astype("<f4")
            reference.tofile(folder / "reference.f32")
            noise.tofile(folder / "noise.f32")
            mask = np.zeros((256, 256), np.uint8)
            # One isolated nonzero pixel still activates its whole latent block.
            mask[32, 48] = 1
            mask[48:80, 48:80] = 255
            Image.fromarray(mask).save(folder / "mask.png")
            support = student.latent_mask(folder / "mask.png")
            for sigma in (0.25, 0.55):
                for steps in (1, 4):
                    result = reference.copy()
                    result[support] += noise[support] * sigma * (steps / 4)
                    name = f"s{round(sigma * 100)}-clamp-{steps}.f32"
                    result.tofile(folder / name)
                    rows.append(
                        dict(
                            angle=int(angle),
                            sigma=sigma,
                            steps=steps,
                            mode="clamp",
                            mask=f"{angle}/mask.png",
                            latent=f"{angle}/{name}",
                        )
                    )
        (self.root / "runs.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in rows)
        )

    def test_fold_outputs_and_no_heldout_leakage(self):
        report = student.evaluate(self.root)
        self.assertEqual(len(report["rows"]), 6)
        mask = student.latent_mask(self.root / "45" / "mask.png")
        self.assertTrue(mask[2, 3])
        ref = student.latent(self.root / "45" / "reference.f32")
        output = self.root / "student" / "45" / "s25.f32"
        before = student.latent(output).copy()
        np.testing.assert_array_equal(before[~mask], ref[~mask])
        # Changing held-out targets must not change predictions for that fold.
        target = self.root / "45" / "s25-clamp-4.f32"
        (student.latent(target) + 3).astype("<f4").tofile(target)
        student.evaluate(self.root)
        np.testing.assert_array_equal(student.latent(output), before)
        self.assertTrue((self.root / "student" / "score.json").is_file())

    def test_metrics_and_invalid_input(self):
        self.assertIsNone(student.metrics(np.zeros(2), np.ones(2))["cosine"])
        self.assertAlmostEqual(student.metrics(np.ones(2), np.ones(2))["cosine"], 1)
        (self.root / "45" / "noise.f32").write_bytes(b"bad")
        with self.assertRaisesRegex(ValueError, "Invalid latent"):
            student.evaluate(self.root)

    def test_missing_control(self):
        path = self.root / "runs.jsonl"
        lines = path.read_text().splitlines()
        path.write_text("\n".join(lines[1:]))
        with self.assertRaisesRegex(ValueError, "Missing clamp run"):
            student.evaluate(self.root)


if __name__ == "__main__":
    unittest.main()
