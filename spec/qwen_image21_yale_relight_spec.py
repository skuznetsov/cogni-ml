"""Guard subject separation, direction pairing, latent math and no-op behavior."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

import mlx.core as mx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from qwen_image21_yale_relight import CHANNELS, SPLITS, TARGETS, Relight, indices, latent, load, manifest
from qwen_image21_apply_yale_relight import infer, portrait, resize_grid


class YaleSpec(unittest.TestCase):
    def test_capacity_checkpoint_and_identity(self):
        for meta, width, depth in [({}, 64, 3), ({"architecture": "wide"}, 128, 5)]:
            net = Relight.from_metadata(64, meta)
            self.assertEqual(net.stem.weight.shape[0], width)
            self.assertEqual([len(net.body), len(net.layers)], [depth] * 2)
            x = mx.ones((1, 12, 12, 64))
            _, angle = net.analyze(x)
            np.testing.assert_array_equal(np.asarray(net(x, angle)[0]), 0)
        with self.assertRaises(ValueError):
            Relight.from_metadata(64, {"architecture": "unknown"})

    def test_loading_and_pairing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "input").mkdir()
            angles = TARGETS + [(v, 10) for v in range(24)]
            rows = []
            for split, people in SPLITS.items():
                for person in people:
                    for a, e in angles:
                        name = f"yaleB{person:02d}_P00A{a:+04d}E{e:+03d}"
                        rows.append(dict(id=person, split=split, az=a, el=e,
                                         key=name.replace("+", "p").replace("-", "m"),
                                         archive_path=f"CroppedYalePNG/{name}.png"))
            path = root / "input/rows.json"
            path.write_text(json.dumps(rows))
            groups, ordered = manifest(root)
            self.assertEqual(len(groups), 38)
            src, dst = indices(ordered)
            for i, j in zip(src, dst):
                self.assertEqual(ordered[i], (-ordered[j][0], ordered[j][1]))
            for prop, invalid in [("split", "test"), ("id", 34), ("key", "../input"), ("az", 1)]:
                bad = [dict(rows[0], **{prop: invalid})] + rows[1:]
                path.write_text(json.dumps(bad))
                with self.assertRaises(ValueError):
                    manifest(root)

    def test_duplicate_and_invalid_tensors(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "z/qwen"
            folder.mkdir(parents=True)
            groups = {i: {(0, 0): str(i)} for i in SPLITS["test"]}
            for i in groups:
                np.zeros((12, 12, 64), "<f4").tofile(folder / f"{i}.f32")
            with self.assertRaisesRegex(ValueError, "Duplicate latent"):
                load(root, "qwen", groups, [(0, 0)], "test", {})
            path = folder / "34.f32"
            with self.assertRaises(ValueError):
                latent(path, 128)
            np.full((12, 12, 64), np.nan, "<f4").tofile(path)
            with self.assertRaises(ValueError):
                latent(path, 64)

    def test_conditioning_and_same_angle_identity(self):
        mx.random.seed(110)
        for channels in CHANNELS.values():
            model = Relight(channels)
            x = mx.random.normal((2, 12, 12, channels))
            _, source = model.analyze(x)
            delta, _ = model(x, source)
            self.assertEqual(np.count_nonzero(np.asarray(delta)), 0)
            stats = dict(mean=np.zeros(channels, np.float32), std=np.ones(channels, np.float32))
            a, s = infer(model, stats, np.asarray(x), [(-35, 15), (-35, 15)])
            b, t = infer(model, stats, np.asarray(x), [(35, 15), (35, 15)])
            np.testing.assert_array_equal(s, t)
            self.assertGreater(float(np.abs(a-b).mean()), 1e-5)

    def test_portrait_changes_only_the_requested_latent_rectangle(self):
        rng = np.random.default_rng(476)
        for channels in CHANNELS.values():
            model = Relight(channels)
            z = rng.normal(size=(32, 32, channels)).astype(np.float32)
            source = z.copy()
            stats = dict(mean=np.zeros(channels, np.float32), std=np.ones(channels, np.float32))
            with tempfile.TemporaryDirectory() as directory:
                folder = Path(directory) / "girl-z"
                portrait(model, stats, z, Path(directory))
                self.assertEqual(source.tobytes(), z.tobytes())
                self.assertEqual(source.tobytes(), (folder / "base.f32").read_bytes())
                outside = np.ones((32, 32), bool)
                outside[11:21, 11:21] = False
                for name in ("neutral", "reverse"):
                    result = latent(folder / f"{name}.f32", channels, 32)
                    self.assertEqual(source[outside].tobytes(), result[outside].tobytes())
                    self.assertTrue(np.any(source[~outside] != result[~outside]))

    def test_latent_grid_interpolation(self):
        z = np.arange(100, dtype=np.float32).reshape(10, 10, 1)
        np.testing.assert_array_equal(resize_grid(z, 10), z)
        np.testing.assert_allclose(resize_grid(np.ones_like(z), 12), 1, rtol=1e-6)
        self.assertEqual(resize_grid(z, 12)[-1, -1, 0], 99)
        with self.assertRaises(ValueError):
            resize_grid(z[:, :9], 12)


if __name__ == "__main__":
    unittest.main()
