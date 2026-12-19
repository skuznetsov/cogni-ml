"""Guard subject separation, direction pairing, latent math and no-op behavior."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

import mlx.core as mx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from qwen_image21_yale_relight import (
    CHANNELS, SPLITS, TARGETS, Relight, agreement, indices, latent, load, manifest, objective,
    parse_args, training_schedule,
)
from qwen_image21_apply_yale_relight import infer, portrait, resize_grid


class YaleSpec(unittest.TestCase):
    def test_cli_preserves_existing_rates_and_requires_paired_targets(self):
        args = ["/unused", "qwen"]
        self.assertEqual(parse_args(args).learning_rate, 0.001)
        self.assertEqual(parse_args(args + ["--architecture", "wide"]).learning_rate, 0.001)
        large = args + ["--architecture", "large"]
        self.assertEqual(parse_args(large).learning_rate, 0.00005)
        self.assertEqual(parse_args(large + ["--learning-rate", "0.0001"]).learning_rate, 0.0001)
        for invalid in (["--consistency", "0.25"], ["--triples", "--batch", "7"],
                        ["--triples", "--consistency", "nan"]):
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                parse_args(args + invalid)

    def test_capacity_checkpoint_and_identity(self):
        variants = [({}, 64, 3), ({"architecture": "wide"}, 128, 5),
                    ({"architecture": "large"}, 256, 8)]
        for meta, width, depth in variants:
            net = Relight.from_metadata(64, meta)
            self.assertEqual(net.stem.weight.shape[0], width)
            self.assertEqual([len(net.body), len(net.layers)], [depth] * 2)
            x = mx.ones((1, 12, 12, 64))
            _, angle = net.analyze(x)
            np.testing.assert_array_equal(np.asarray(net(x, angle)[0]), 0)
        with self.assertRaises(ValueError):
            Relight.from_metadata(64, {"architecture": "unknown"})

    def test_triplet_schedule_uses_two_lights_and_never_the_target(self):
        angles = TARGETS + [(v, 10) for v in range(24)]
        schedule, digest = training_schedule(23, 40, 24, 28, angles, True)
        self.assertEqual(len(schedule), 40)
        self.assertEqual(digest, training_schedule(23, 40, 24, 28, angles, True)[1])
        self.assertNotEqual(digest, training_schedule(24, 40, 24, 28, angles, True)[1])
        for people, source, target in schedule:
            self.assertEqual(people.size, 24)
            np.testing.assert_array_equal(people[:12], people[12:])
            np.testing.assert_array_equal(target[:12], target[12:])
            self.assertTrue(np.all(source[:12] != source[12:]))
            self.assertTrue(np.all(source != target))
            self.assertTrue(np.all((source >= 0) & (source < len(angles))))
            self.assertTrue(np.all((people >= 0) & (people < 28)))
            for i, j in zip(source[:8], target[:8]):
                a, e = angles[i]
                self.assertIn(angles[j], TARGETS)
                self.assertEqual(angles[j], (-a, e))
        with self.assertRaises(ValueError):
            training_schedule(1, 1, 7, 28, angles, True)

    def test_consistency_compares_outputs_instead_of_deltas(self):
        x = mx.array([1., 2., 3., 4.]).reshape(4, 1, 1, 1)
        target = mx.array([3., 8., 3., 8.]).reshape(x.shape)
        weight = mx.ones((1, 1, 1, 1))
        self.assertEqual(agreement(x + (target - x), weight).item(), 0)
        self.assertEqual(agreement(x, weight).item(), 4)
        grad = mx.grad(lambda z: agreement(z, weight))(x)
        np.testing.assert_array_equal(np.asarray(grad).ravel(), [-2., -2., 2., 2.])

    def test_objective_keeps_supervision_when_sources_agree(self):
        x = mx.array([1., 2., 3., 4.]).reshape(4, 1, 1, 1)
        target = mx.zeros_like(x)
        light = mx.zeros((4, 2))
        weight = mx.ones((1, 1, 1, 1))

        def loss(pred, strength):
            def frozen(noisy, requested):
                return pred - x, light
            return objective(frozen, x, target, light, light, weight, strength).item()

        self.assertAlmostEqual(loss(x, 0.25) - loss(x, 0), 1.0, places=5)
        self.assertAlmostEqual(loss(target, 0.25), loss(target, 0))
        self.assertGreater(loss(target + 1, 0.25), loss(target, 0.25))

    def test_preexisting_pair_schedule_is_unchanged(self):
        angles = TARGETS + [(v, 10) for v in range(24)]
        schedule, _ = training_schedule(8461, 3, 7, 28, angles, False)
        rng = np.random.default_rng(8461)
        src, dst = np.array(indices(angles), dtype=np.int32)
        # Reference order of draws from the original pair-only trainer.
        for row in schedule:
            person = rng.integers(28, size=7, dtype=np.int32)
            s = rng.integers(len(angles), size=7, dtype=np.int32)
            t = (s + rng.integers(1, len(angles), size=7, dtype=np.int32)) % len(angles)
            pick = rng.integers(len(src), size=7 // 3)
            s[:len(pick)], t[:len(pick)] = src[pick], dst[pick]
            np.testing.assert_array_equal(row, np.stack([person, s, t]))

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
