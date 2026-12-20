import importlib.util
import tempfile
from itertools import product
import unittest
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location("scene_adapter", Path(__file__).resolve().parents[1] / "scripts/qwen_image21_scene_adapter.py")
adapter = importlib.util.module_from_spec(spec)
spec.loader.exec_module(adapter)


class SceneContract(unittest.TestCase):
    def test_feature_validation_and_patch_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "feature.f32"
            x = np.arange(96 * 96 * 6, dtype="<f4").reshape(96, 96, 6)
            x.tofile(path)
            np.testing.assert_array_equal(adapter.read_tensor(path, x.shape), x)
            path.write_bytes(b"bad")
            with self.assertRaises(ValueError):
                adapter.read_tensor(path, x.shape)
            x[0, 0, 0] = np.nan
            x.tofile(path)
            with self.assertRaises(ValueError):
                adapter.read_tensor(path, x.shape)

    def test_codec_sizes(self):
        self.assertEqual(adapter.CHANNELS, {"qwen": 64, "ideogram": 128})

    def test_object_schema_cannot_load_a_single_sphere_adapter(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            codec = "qwen"
            tensors = [np.zeros(shape, dtype=np.float32) for shape in adapter.shapes(codec, objects=True)]
            adapter.export(p, codec, tensors[:-1], tensors[-1], objects=True)
            data = (p / "scene_objects_qwen.bin").read_bytes()
            self.assertEqual(data[:8], b"SCNOBJ02")
            with self.assertRaises(FileNotFoundError):
                adapter.load(p, codec)
            (p / "scene_objects_qwen.bin").write_bytes(b"SCNADP01" + data[8:])
            with self.assertRaises(ValueError):
                adapter.load(p, codec, objects=True)

    def test_mlx_patch_order(self):
        import mlx.core as mx
        x = np.arange(96 * 96 * 6, dtype=np.float32).reshape(1, 96, 96, 6)
        y = np.array(adapter.patchify(mx.array(x)))
        np.testing.assert_array_equal(y[0, 1, 2], x[0, 8:16, 16:24].reshape(-1))

    def test_crystal_mlx_agreement(self):
        import os
        import subprocess
        import mlx.core as mx
        root = Path(__file__).resolve().parents[1]
        rng = np.random.default_rng(17)
        for codec, objects in product(adapter.CHANNELS, (False, True)):
            with tempfile.TemporaryDirectory() as tmp:
                p = Path(tmp)
                arrays = [rng.normal(0, 0.03, s).astype(np.float32) for s in adapter.shapes(codec, objects=objects)]
                adapter.export(p, codec, arrays[:-1], arrays[-1], objects=objects)
                x = rng.normal(0, 0.5, (96, 96, 6)).astype("<f4")
                x.tofile(p / "input")
                w, baseline = adapter.load(p, codec, objects=objects)
                expected = np.asarray(adapter.forward(mx.array(x[None]), w, baseline))[0]
                program = """
require "./src/ml/models/qwen_image21/studio/scene_adapter"
dir = ENV["SCENE_TMP"]
x = File.open(File.join(dir, "input"), "rb") do |io|
  Array(Float32).new(96 * 96 * 6) { io.read_bytes(Float32, IO::ByteFormat::LittleEndian) }
end
y = ML::QwenImage21::Studio::SceneAdapter.load(dir, ENV["SCENE_CODEC"], objects: ENV["OBJECTS"] == "1").predict(x)
File.open(File.join(dir, "output"), "wb") do |io|
  y.each { |v| io.write_bytes(v, IO::ByteFormat::LittleEndian) }
end
"""
                subprocess.run(["crystal", "eval", program], cwd=root, check=True,
                               env={**os.environ, "SCENE_TMP": tmp, "SCENE_CODEC": codec, "OBJECTS": str(int(objects))})
                actual = np.fromfile(p / "output", dtype="<f4").reshape(expected.shape)
                np.testing.assert_allclose(actual, expected, atol=2e-5, rtol=2e-4)

    def test_training_and_prediction_without_test_targets(self):
        import argparse
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            (p / "features").mkdir()
            (p / "z" / "qwen").mkdir(parents=True)
            import json
            rows = [{"key": s, "split": s} for s in ("train", "val", "test")]
            (p / "rows.json").write_text(json.dumps(rows))
            for r in rows:
                np.zeros((96, 96, 6), dtype="<f4").tofile(p / "features" / (r["key"] + ".f32"))
            for s in ("train", "val"):
                np.ones((12, 12, 64), dtype="<f4").tofile(p / "z" / "qwen" / (s + ".f32"))
            adapter.train(argparse.Namespace(root=tmp, codec="qwen", output=str(p / "weights"),
                                              epochs=1, batch=1, lr=0.001, seed=42))
            adapter.predict(argparse.Namespace(root=tmp, codec="qwen", weights=str(p / "weights"),
                                                output=str(p / "pred"), split="test"))
            self.assertEqual((p / "pred" / "test.f32").stat().st_size, 12 * 12 * 64 * 4)
