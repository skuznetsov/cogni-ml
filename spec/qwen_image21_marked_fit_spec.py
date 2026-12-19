"""Offline tests for the marked scene fitter."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import qwen_image21_marked_fit as fit


class MarkedFitSpec(unittest.TestCase):
    def make_data(self, root):
        rows = [{"key": k, "split": s} for k, s in
                (("train0", "train"), ("train1", "train"), ("val0", "val"),
                 ("t00", "test"))]
        (root / "rows.json").write_text(json.dumps(rows))
        (root / "features").mkdir()
        (root / "z" / "qwen").mkdir(parents=True)
        rng = np.random.default_rng(1)
        for row in rows[:-1]:
            key = row["key"]
            rng.random((96, 96, 6), dtype=np.float32).astype("<f4").tofile(
                root / "features" / f"{key}.f32")
            rng.random((12, 12, 64), dtype=np.float32).astype("<f4").tofile(
                root / "z" / "qwen" / f"{key}.f32")
        # Test tensors are absent, including the marked variants.

    def test_split_isolation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.make_data(root)
            original = fit.adapter.read_tensor
            opened = []

            def checked(path, shape):
                opened.append(Path(path).stem)
                return original(path, shape)

            with patch.object(fit.adapter, "read_tensor", checked):
                x, y, vx, vy = fit.load_splits(root, "qwen")
            self.assertEqual(set(opened), {"train0", "train1", "val0"})
            self.assertEqual((len(x), len(y), len(vx), len(vy)), (2, 2, 1, 1))
            self.assertTrue(np.all(fit.spatial_weights(x) >= 1))

    def test_tiny_training(self):
        try:
            import mlx.core  # noqa: F401
        except ImportError:
            self.skipTest("MLX unavailable")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.make_data(root)
            out = root / "out"
            script = Path(fit.__file__).resolve()
            env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONPATH=str(script.parent))
            subprocess.run([sys.executable, str(script), str(root), "qwen", "--epochs", "2",
                            "--batch", "1", "--output", str(out)], env=env, check=True)
            metrics = json.loads((out / "marked_fit_qwen.json").read_text())
            self.assertTrue(np.isfinite(metrics["best_val_loss"]))
            self.assertIn(metrics["best_epoch"], (1, 2))
            weights, baseline = fit.adapter.load(out, "qwen")
            self.assertEqual(tuple(baseline.shape), (12, 12, 64))
            self.assertEqual(len(weights), 6)


if __name__ == "__main__":
    unittest.main()
