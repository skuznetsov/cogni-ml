import importlib.util
from pathlib import Path
import unittest

spec = importlib.util.spec_from_file_location(
    "light_channels", Path(__file__).resolve().parents[1] / "scripts/qwen_image21_light_channels.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
np = module.np


class LightChannelsSpec(unittest.TestCase):
    def test_intervention_masks(self):
        clean = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
        lit = clean + 100
        selected = np.array([1, 3])
        top = module.intervention(clean, lit, selected, "top")
        rest = module.intervention(clean, lit, selected, "rest")
        random = module.intervention(clean, lit, selected, "random")
        np.testing.assert_array_equal(top[..., selected], lit[..., selected])
        np.testing.assert_array_equal(top[..., [0, 2]], clean[..., [0, 2]])
        np.testing.assert_array_equal(rest[..., selected], clean[..., selected])
        np.testing.assert_array_equal(rest[..., [0, 2]], lit[..., [0, 2]])
        np.testing.assert_array_equal(random, top)
        np.testing.assert_array_equal(clean, np.arange(24).reshape(2, 3, 4))

    def test_intervention_rejects_invalid_mode(self):
        with self.assertRaises(ValueError):
            module.intervention(np.zeros(4), np.zeros(4), [0], "unknown")

    def test_channel_projection(self):
        train = np.array([[2., 2., 0.], [-3., -3., 0.]])
        axes = module.basis(train.T @ train)
        test = np.array([[5., 1., -6.], [0., 0., 0.]])
        np.testing.assert_allclose(module.project(test, axes, 1), [[3., 3., 0.], [0., 0., 0.]])
        np.testing.assert_allclose(module.project(test, axes, 3), test, atol=1e-9)

    def test_concentration(self):
        result = module.concentration(np.array([1., 9., 0.]))
        self.assertEqual(result["ranking"], [1, 0, 2])
        self.assertEqual(result["channels_for_90pct"], 1)
        self.assertEqual(result["top8_share"], 1.)

    def test_probe_generalizes_without_identity(self):
        rng = np.random.default_rng(10)
        features, targets = {}, {}
        for split, n in (("train", 500), ("val", 30), ("test", 30)):
            x = rng.normal(size=(n, 9, 15))
            features[split] = x
            targets[split] = np.stack([x[:, 0, 0] * 20, x[:, 1, 0] * 10], axis=1)
        for channels in ([0], list(range(15))):
            result = module.ridge_probe(features, targets, channels)
            self.assertGreater(result["r2_vs_train_mean"], 0.95)

    def test_constant_baseline(self):
        truth = np.array([[1., 2.], [3., 4.]])
        baseline = truth.mean(0)
        result = module.score(np.broadcast_to(baseline, truth.shape), truth, baseline)
        self.assertAlmostEqual(result["r2_vs_train_mean"], 0.)


if __name__ == "__main__":
    unittest.main()
