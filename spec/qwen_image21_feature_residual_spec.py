"""Offline checks for the feature predictor export, independent of VAE weights."""
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
from mlx.utils import tree_flatten
import numpy as np

SPEC = importlib.util.spec_from_file_location(
    "trainer", Path(__file__).resolve().parents[1] / "scripts/qwen_image21_train_feature_residual.py")
trainer = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(trainer)


def forward(x, weights):
    w1, b1, w2, b2 = weights
    return np.maximum(x @ w1 + b1, 0.) @ w2 + b2


class FeatureResidualTest(unittest.TestCase):
    def test_spatial_halo_keeps_centers_and_replicates_only_image_borders(self):
        class Fixed:
            def integers(self, *args, **kwargs):
                return np.array([0, 504, 32, 0, 504, 45]).reshape(2, 3, 1, 1)

        with tempfile.TemporaryDirectory() as folder:
            scene = Path(folder) / "a"
            scene.mkdir()
            grid = np.arange(512*512, dtype="f").reshape(512, 512)
            for i in range(5):
                (grid + i).tofile(scene / f"{i}.f32")
            plain = trainer.read_scenes(Path(folder), ["a"], 1, 3, Fixed(), {})
            halo = trainer.read_scenes(Path(folder), ["a"], 1, 3, Fixed(), {}, halo=1)
            np.testing.assert_array_equal(plain, halo[:, 1:-1, 1:-1])
            self.assertEqual(halo[0, 0, 0, 0], grid[0, 0])
            self.assertEqual(halo[1, -1, -1, 0], grid[-1, -1])
            self.assertEqual(halo[2, 0, -1, 0], grid[31, 53])
            wide = trainer.read_scenes(Path(folder), ["a"], 1, 3, Fixed(), {}, halo=4)
            np.testing.assert_array_equal(plain, wide[:, 4:-4, 4:-4])
            self.assertEqual(wide[2, 0, -1, 0], grid[28, 56])
            np.testing.assert_array_equal(wide[0, :5, :5, 0], np.zeros((5, 5)))
            np.testing.assert_array_equal(wide[1, -5:, -5:, 0], np.full((5, 5), grid[-1, -1]))

    def test_depthwise_orientation_before_relu_and_export(self):
        # An asymmetric filter distinguishes cross-correlation from convolution.
        c, width = 3, 2
        model = trainer.Predictor(c, width, spatial=True)
        first = np.zeros((width, 3*c), "f")
        first[0, 0], first[1, 1] = 1, 1
        model.hidden.weight = mx.array(first)
        model.hidden.bias = mx.array([-.5, .25])
        taps = np.zeros((8, width), "f")
        taps[2, 0], taps[6, 1] = -.5, 2
        model.neighbors = mx.array(taps)
        model.delta.weight = mx.array(np.tile(np.eye(2, dtype="f"), (c, 1)))
        x = np.zeros((1, 5, 6, 3*c), "f")
        x[0, 1, 3, 0] = -4
        x[0, 3, 2, 1] = 3
        result = np.asarray(model(mx.array(x)))
        self.assertEqual(result.shape, (1, 3, 4, 2*c))
        np.testing.assert_allclose(result[0, 1, 1, :2], [1.75, 6.75])
        kernel = trainer.spatial_kernel(model)
        self.assertEqual(kernel.shape, (3, 3, width))
        np.testing.assert_array_equal(kernel[1, 1], [0, 0])
        self.assertEqual(kernel[0, 2, 0], -.5)
        self.assertEqual(kernel[2, 1, 1], 2)

    def test_spatial_export_keeps_shortcut_pointwise_for_both_vaes(self):
        rng = np.random.default_rng(514)
        mx.random.seed(91)
        for codec, c in trainer.CHANNELS.items():
            raw = rng.normal(size=(4, 7, 8, 3*c)).astype("f")
            stats = trainer.normalization(raw, c)
            mu, std, scale = stats
            a, b, d = np.split(raw, 3, axis=-1)
            x = (np.concatenate([a-b, b, d-b], axis=-1)-mu)/std
            net = trainer.Predictor(c, 7, spatial=True)
            net.neighbors = mx.array(rng.normal(size=(8, 7)).astype("f")*.1)
            q = ((2*b-a-d)/8)[:, 1:-1, 1:-1]
            expected = np.concatenate([q, q], axis=-1) + scale*np.asarray(net(mx.array(x)))
            weights = trainer.export_weights(net, stats, c)
            kernel = trainer.spatial_kernel(net)
            actual = trainer.predict_export(raw, weights, kernel)
            np.testing.assert_allclose(actual, expected, atol=2.e-6)
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder)
                trainer.save(path, codec, weights, kernel)
                meta = json.loads((path / "meta.json").read_text())
                self.assertEqual((meta["version"], meta["context_channels"]), (2, 7))
                np.testing.assert_array_equal(np.fromfile(path / "spatial.f32", "<f4"), kernel.ravel())
                kernel[1, 1, 0] = 1
                with self.assertRaises(ValueError):
                    trainer.save(path, codec, weights, kernel)

    def test_neighbor_adapter_preserves_constant_fields_and_frozen_layers(self):
        rng = np.random.default_rng(771)
        c, width = 5, 4
        base = trainer.Predictor(c, width)
        raw = rng.normal(size=(4, 6, 7, 3*c)).astype("f")
        packed = trainer.export_weights(base, trainer.normalization(raw, c), c)
        net = trainer.Predictor(c, width, spatial=True)
        net.freeze_pointwise(packed)
        self.assertEqual([key for key, _ in tree_flatten(net.trainable_parameters())], ["neighbors"])
        net.neighbors = mx.array(rng.normal(size=(8, width)).astype("f")*.1)
        folded, kernel = trainer.export_adapter(packed, trainer.spatial_kernel(net))
        for scene in (raw, np.broadcast_to(raw[:, :1, :1], raw.shape).copy()):
            result = trainer.predict_export(scene, folded, kernel)
            a, b, d = np.split(scene[:, 1:-1, 1:-1], 3, axis=-1)
            q = (2*b-a-d)/8
            expected = np.concatenate([q, q], axis=-1) + np.asarray(net(mx.array(scene)))
            np.testing.assert_allclose(result, expected, atol=1.e-6)
        # The second scene is spatially uniform. Folding cannot change its response.
        np.testing.assert_allclose(result, forward(scene[:, 1:-1, 1:-1], packed), atol=1.e-6)
        with self.assertRaises(ValueError):
            trainer.export_adapter(packed, np.full_like(kernel, 1/9))

    def test_refine_requires_matching_sources_and_intact_pointwise_export(self):
        c = trainer.CHANNELS["ideogram"]
        net = trainer.Predictor(c, 2)
        stats = (np.zeros(3*c, "f"), np.ones(3*c, "f"), np.ones(2*c, "f"))
        packed = trainer.export_weights(net, stats, c)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            args = SimpleNamespace(codec="ideogram", width=2, train=["a"], valid=["b"], refine=path)
            sources = {"hash-a": "a", "hash-b": "b"}
            trainer.save(path, args.codec, packed)
            (path / "selection.json").write_text(json.dumps(dict(
                train=args.train, valid=args.valid, source_sha256=sources)))
            for a, b in zip(packed, trainer.load_pointwise(args, sources)):
                np.testing.assert_array_equal(a, b)
            with self.assertRaisesRegex(ValueError, "split mismatch"):
                trainer.load_pointwise(args, {"other": "a", "hash-b": "b"})
            with (path / "b1.f32").open("ab") as f:
                f.write(b"x")
            with self.assertRaisesRegex(ValueError, "weight size"):
                trainer.load_pointwise(args, sources)

    def test_two_scale_frozen_export_matches_direct_neighborhood_for_both_codecs(self):
        rng = np.random.default_rng(451)
        mx.random.seed(872)
        for codec, c in trainer.CHANNELS.items():
            width = 6
            raw = rng.normal(size=(2, 16, 17, 3*c)).astype("f")
            net = trainer.Predictor(c, width, multiscale=True)
            base = trainer.Predictor(c, width)
            packed = trainer.export_weights(base, trainer.normalization(raw, c), c)
            net.freeze_pointwise(packed)
            taps = np.zeros((16, width), "f")
            taps[2, :] = .13
            taps[8 + 6, :] = -.37
            net.neighbors = mx.array(taps)
            w1, b1, w2, b2 = packed
            h = raw @ w1 + b1
            center = h[:, 4:-4, 4:-4].copy()
            expected = center.copy()
            expected[..., -width:] += (
                .13 * (h[:, 3:-5, 5:-3] - center)
                - .37 * (h[:, 8:, 4:-4] - center))[..., -width:]
            expected = np.maximum(expected, 0) @ w2 + b2
            a, b, d = np.split(raw[:, 4:-4, 4:-4], 3, axis=-1)
            q = (2*b-a-d)/8
            direct = np.concatenate([q, q], axis=-1) + np.asarray(net(mx.array(raw)))
            np.testing.assert_allclose(direct, expected, atol=2.e-6)
            folded, kernel = trainer.export_adapter(packed, trainer.spatial_kernel(net))
            np.testing.assert_allclose(trainer.predict_export(raw, folded, kernel), expected, atol=2.e-6)
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder)
                trainer.save(path, codec, folded, kernel)
                meta = json.loads((path / "meta.json").read_text())
                self.assertEqual((meta["version"], meta["dilations"]), (3, [1, 4]))
                self.assertEqual(meta["spatial"], "depthwise3x3_multiscale_clamp")
                np.testing.assert_array_equal(np.fromfile(path / "spatial.f32", "<f4"), kernel.ravel())
                kernel[1, 1, 1, 0] = 1
                with self.assertRaises(ValueError):
                    trainer.save(path, codec, folded, kernel)

    def test_light_losses_detect_highlight_damage_and_signed_shadow_reversal(self):
        # Same RGB error at a bright peak and in flat shade must score differently.
        target = np.full((1, 6, 6, 3), -.5, "f")
        target[:, 2, 3] = .96
        def scores(p, t):
            return np.array([v.item() for v in trainer.light_losses(mx.array(p), mx.array(t))])
        np.testing.assert_array_equal(scores(target, target), [0., 0.])
        dim = target.copy()
        dim[:, 2, 3] -= .2
        flat = target.copy()
        flat[:, 3, 1] -= .2
        self.assertGreater(scores(dim, target)[0], 2 * scores(flat, target)[0])
        shadow = np.full_like(target, -.25)
        shadow[:, :, 3:] = .25
        self.assertAlmostEqual(scores(shadow + .125, shadow)[1], 0, places=4)
        self.assertGreater(scores(-shadow, shadow)[1], 50)
        self.assertAlmostEqual(scores(-shadow, shadow)[1], scores(-shadow.transpose(0, 2, 1, 3),
                               shadow.transpose(0, 2, 1, 3))[1], places=4)
        for plane in (-1., 1.):
            self.assertTrue(np.isfinite(scores(target, np.full_like(target, plane))).all())

    def test_quadratic_control_reconstructs_both_intervals(self):
        rng = np.random.default_rng(42)
        for c in trainer.CHANNELS.values():
            coeff = rng.normal(size=(3, 9, c)).astype("f")

            def response(t):
                return coeff[0] + coeff[1]*t + coeff[2]*t*t

            anchors = [response(t) for t in (-1., 0., 1.)]
            deltas = forward(np.hstack(anchors), trainer.fixed_weights(c))
            for index, correction in enumerate(np.hsplit(deltas, 2)):
                for u in (0., .25, .5, .75, 1.):
                    chord = (1-u)*anchors[index] + u*anchors[index+1]
                    actual = chord + 4*u*(1-u)*correction
                    np.testing.assert_allclose(actual, response(index-1+u), atol=1.e-6)

    def test_export_preserves_normalization_bias_and_shortcut(self):
        mx.random.seed(7)
        rng = np.random.default_rng(53)
        for c in trainer.CHANNELS.values():
            data = rng.normal(size=(8, 2, 2, 5*c)).astype("f")
            mu, std, scale = trainer.normalization(data, c)
            a, b, d = np.split(data[..., :3*c], 3, axis=-1)
            x = (np.concatenate([a-b, b, d-b], axis=-1)-mu) / std
            net = trainer.Predictor(c, 16)
            net.delta.bias = mx.array(rng.normal(size=2*c).astype("f"))
            q = (2*b-a-d) / 8
            expected = np.concatenate([q, q], axis=-1) + scale*np.asarray(net(mx.array(x)))
            weights = trainer.export_weights(net, (mu, std, scale), c)
            actual = forward(data[..., :3*c], weights)
            np.testing.assert_allclose(actual, expected, atol=1.e-6)


if __name__ == "__main__":
    unittest.main()
