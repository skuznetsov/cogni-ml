"""Offline contract tests for candidate encoding and frozen forward replay."""

import json
import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

import scene_rank_images as rank


class RankImagesSpec(unittest.TestCase):
    def test_packing_round_trip(self):
        x = np.arange(64 * 64 * 32, dtype=np.float32).reshape(64, 64, 32)
        np.testing.assert_array_equal(rank.unpack(rank.pack(x)), x)

    def test_text_tensor(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "input.safetensors"
            header = json.dumps(
                {"text": {"dtype": "F32", "shape": [2, 3], "data_offsets": [0, 24]}}
            ).encode()
            data = np.arange(6, dtype="<f4").tobytes()
            path.write_bytes(struct.pack("<Q", len(header)) + header + data)
            self.assertEqual(rank.read_text(path), (data, 2))

    def test_native_contracts_and_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            image = root / "image.png"
            Image.new("RGB", (512, 512)).save(image)
            rows = [
                {
                    "id": f"case{i}",
                    "source": str(image),
                    "frames": [str(image)] * 4,
                    "pair": 16 + i // 8,
                }
                for i in range(64)
            ]
            (root / "cases.json").write_text(json.dumps(rows))
            runner = root / "runner"
            runner.write_bytes(b"fake runner")
            cond = root / "cond"
            cond.mkdir()
            text = root / "input.safetensors"
            header = json.dumps(
                {"text": {"dtype": "F32", "shape": [2, 3], "data_offsets": [0, 24]}}
            ).encode()
            text.write_bytes(struct.pack("<Q", len(header)) + header + bytes(24))

            def fake_run(cmd, check):
                self.assertTrue(check)
                action = cmd[1]
                if action == "encode":
                    jobs = json.loads(Path(cmd[2]).read_text())
                    for job in jobs:
                        np.full(rank.SHAPES["qwen"], 2, dtype="<f4").tofile(
                            Path(cmd[3]) / (job["id"] + ".f32")
                        )
                elif action == "encode-batch":
                    jobs = json.loads(Path(cmd[3]).read_text())
                    for job in jobs:
                        np.full(rank.SHAPES["ideo"], 2, dtype="<f4").tofile(
                            job["output"]
                        )
                elif action == "run":
                    jobs = json.loads(Path(cmd[2]).read_text())
                    self.assertEqual(len(jobs), 66)
                    for job in jobs:
                        base = Path(cmd[3])
                        (base / (job["id"] + ".clean")).write_bytes(
                            (base / (job["id"] + ".sample")).read_bytes()
                        )
                elif action == "forward":
                    jobs = json.loads(Path(cmd[6]).read_text())
                    self.assertEqual(len(jobs), 65)
                    for job in jobs:
                        Path(job["output"]).write_bytes(Path(job["input"]).read_bytes())
                else:
                    self.fail(action)

            for kind in ("qwen", "ideo"):
                base = ["rank", str(root), kind, "--runner", str(runner)]
                extra = ["--model", str(root)] if kind == "ideo" else []
                with patch.object(rank.subprocess, "run", side_effect=fake_run):
                    with patch("sys.argv", base + extra + ["--encode-only"]):
                        rank.main()
                    forward = (
                        ["--packed-model", str(root), "--conditioning", str(text)]
                        if kind == "ideo"
                        else ["--conditioning", str(cond)]
                    )
                    with patch("sys.argv", base + forward + ["--forward-only"]):
                        rank.main()
                with np.load(root / kind / "case0.npz") as result:
                    shape = rank.SHAPES[kind]
                    self.assertEqual(result["target"].shape, shape)
                    expected = (
                        np.float32(1) - rank.SIGMA
                    ) * 2 + rank.SIGMA * np.random.default_rng(
                        rank.SEED
                    ).standard_normal(shape, dtype=np.float32)
                    np.testing.assert_array_equal(result["prediction"], expected)
                    self.assertEqual(int(result["seed"]), rank.SEED)

    def test_duplicate_ids_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            image = root / "image.png"
            Image.new("RGB", (512, 512)).save(image)
            row = {
                "id": "same",
                "source": str(image),
                "frames": [str(image)] * 4,
                "pair": 16,
            }
            (root / "cases.json").write_text(json.dumps([row] * 64))
            with self.assertRaisesRegex(ValueError, "duplicate"):
                rank.load_cases(root)


if __name__ == "__main__":
    unittest.main()
