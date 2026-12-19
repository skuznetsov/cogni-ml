"""CPU-only contract tests for paired Yale relighting evaluation."""

import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image


SOURCE = Path(__file__).resolve().parents[1] / "scripts/qwen_image21_evaluate_yale_relight.py"
SPEC = importlib.util.spec_from_file_location("yale_evaluator", SOURCE)
evaluator = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(evaluator)


class YaleEvaluationSpec(unittest.TestCase):
    def test_target_and_noop_separate_lighting_transfer(self):
        source = np.full((192, 192), 0.3)
        target = source.copy()
        target[80:120, 72:96] += 0.3
        target[80:120, 96:120] -= 0.2
        perfect = evaluator.measure(target, source, target)
        noop = evaluator.measure(source, source, target)
        self.assertEqual(perfect["nose_mae"], 0)
        self.assertAlmostEqual(perfect["nose_signed_transfer"], 1)
        self.assertEqual(noop["nose_signed_transfer"], 0)
        self.assertGreater(noop["nose_mae"], 0)
        self.assertGreater(perfect["nose_signed_asymmetry_change"], 0)
        self.assertIsNone(perfect["left_eye_signed_transfer"])

    def test_eye_contrast_responds_to_local_bright_spot(self):
        flat = np.full((34, 46), 0.3)
        spot = flat.copy()
        spot[12:16, 20:24] = 0.95
        self.assertGreater(evaluator.peak_contrast(spot), evaluator.peak_contrast(flat))

    def test_cli_preserves_heldout_labels_and_paired_baselines(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = np.full((192, 192), 70, dtype=np.uint8)
            target = source.copy()
            target[80:120, 72:96] = 140
            target[80:120, 96:120] = 30
            for name, image in (("source", source), ("target", target)):
                Image.fromarray(image).save(root / f"{name}.png")
            row = dict(key="subject01-az35", id=1, az=35, el=0, split="heldout",
                       source="source.png", target="target.png", pred="target.png",
                       oracle="target.png", noop="source.png")
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps([row, dict(row, key="subject02-az35",
                                                       id=2, pred="source.png")]))
            output = root / "report.json"
            subprocess.run([sys.executable, str(SOURCE), str(manifest), str(output)], check=True)
            report = json.loads(output.read_text())
            first, second = report["pairs"]
            self.assertEqual((first["id"], first["az"], first["el"], first["split"]),
                             (1, 35, 0, "heldout"))
            self.assertGreater(first["paired"]["noop_minus_pred_nose_mae"], 0)
            self.assertEqual(second["paired"]["noop_minus_pred_nose_mae"], 0)
            self.assertEqual(first["metrics"]["oracle"]["nose_mae"], 0)
            self.assertEqual(report["subject_count"], 2)
            self.assertAlmostEqual(report["subject_macro"]["pred.nose_signed_transfer"]["mean"], 0.5)

    def test_duplicate_keys_and_wrong_dimensions_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            Image.fromarray(np.zeros((10, 10), dtype=np.uint8)).save(root / "small.png")
            row = dict(key="a", id=1, az=0, el=0, source="small.png", target="small.png",
                       pred="small.png", oracle="small.png")
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps([row, row]))
            command = [sys.executable, str(SOURCE), str(manifest), str(root / "out.json")]
            duplicate = subprocess.run(command, capture_output=True, text=True)
            self.assertNotEqual(duplicate.returncode, 0)
            self.assertIn("duplicate manifest keys", duplicate.stderr)
            manifest.write_text(json.dumps([row]))
            dimensions = subprocess.run(command, capture_output=True, text=True)
            self.assertNotEqual(dimensions.returncode, 0)
            self.assertIn("expected 192x192", dimensions.stderr)


if __name__ == "__main__":
    unittest.main()
