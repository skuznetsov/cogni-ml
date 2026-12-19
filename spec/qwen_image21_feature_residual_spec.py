"""Offline checks for the feature predictor export, independent of VAE weights."""
import importlib.util
import unittest
from pathlib import Path

import mlx.core as mx
import numpy as np

SPEC = importlib.util.spec_from_file_location(
    "trainer", Path(__file__).resolve().parents[1] / "scripts/qwen_image21_train_feature_residual.py")
trainer = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(trainer)


def forward(x, weights):
    w1, b1, w2, b2 = weights
    return np.maximum(x @ w1 + b1, 0.) @ w2 + b2


class FeatureResidualTest(unittest.TestCase):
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
