import array
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

SCRIPT = Path(__file__).with_name("compare.py")


class CompareTest(unittest.TestCase):
    def trace(self, path, values, shape=None):
        path.mkdir()
        (path / "logits.f32").write_bytes(array.array("f", values).tobytes())
        entry = {"name": "logits", "file": "logits.f32", "dtype": "f32le", "shape": shape or [3, 1, 1, 1]}
        (path / "manifest.jsonl").write_text(json.dumps(entry) + "\n")
        (path / "run.json").write_text(json.dumps({
            "loops": 2, "kv_mode": "per_loop", "kv_dtype": "f16", "context": 4096,
            "batch": 1, "flash": 0, "ids": [1],
        }))

    def test_metrics_and_thresholds(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp) / "a", Path(tmp) / "b"
            self.trace(a, [1, 2, 3])
            self.trace(b, [1, 4, 3])
            p = subprocess.run([sys.executable, SCRIPT, a, b, "--top-k", "2", "--max-abs", "1"], capture_output=True, text=True)
            self.assertEqual(p.returncode, 1)
            row = json.loads(p.stdout)
            self.assertEqual(row["max_abs"], 2)
            self.assertEqual(row["first_greedy_mismatch"], 0)
            self.assertEqual(row["rows"][0]["reference_margin"], 1)

    def test_scope_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp) / "a", Path(tmp) / "b"
            self.trace(a, [1, 2, 3])
            self.trace(b, [1, 2, 3])
            meta = json.loads((b / "run.json").read_text())
            meta["ids"] = [2]
            (b / "run.json").write_text(json.dumps(meta))
            p = subprocess.run([sys.executable, SCRIPT, a, b], capture_output=True, text=True)
            self.assertEqual(p.returncode, 2)
            self.assertIn("scope mismatch: ids", p.stderr)

    def test_nonfinite_and_shape(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp) / "a", Path(tmp) / "b"
            self.trace(a, [1, 2, 3])
            self.trace(b, [1, float("nan"), 3])
            p = subprocess.run([sys.executable, SCRIPT, a, b], capture_output=True, text=True)
            self.assertEqual(p.returncode, 2)
            self.assertIn("Non-finite", p.stderr)
            (b / "logits.f32").write_bytes(b"")
            p = subprocess.run([sys.executable, SCRIPT, a, b], capture_output=True, text=True)
            self.assertEqual(p.returncode, 2)
            self.assertIn("Wrong file size", p.stderr)


if __name__ == "__main__":
    unittest.main()
