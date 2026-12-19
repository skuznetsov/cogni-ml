"""Check feature-loss isolation, translated inputs and calibration label binding."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import mlx.core as mx
import numpy as np
from qwen_image21_phase_carry import Cache
from qwen_image21_phase_carry_bench import correct, verify_fold_pair
from qwen_image21_phase_carry_fit import feature_errors, training_loss
from qwen_image21_phase_feature_targets import label_hash, targets
from qwen_image21_phase_regional import objective
from qwen_image21_phase_student import Source, digest


class FeatureChecks(unittest.TestCase):
    def test_supervision_arms(self):
        values = mx.ones((2, 8))
        latent = mx.array(0.5)
        baseline = objective(values[:, :6], latent, "spectral")
        self.assertEqual(
            training_loss(values, latent, "fold_rgb").item(), baseline.item()
        )
        self.assertAlmostEqual(
            (training_loss(values, latent, "fold_features") - baseline).item(),
            0.60,
            places=5,
        )
        for arm, expected in (("fold_rgb", 0.0), ("fold_features", 0.15)):
            grad = mx.grad(lambda x: training_loss(x, latent, arm))(values)
            np.testing.assert_allclose(np.asarray(grad[:, 6:]), expected, atol=1e-6)
        with self.assertRaises(ValueError):
            training_loss(values[:, :6], latent, "fold_features")

    def test_tap_order_identity_and_detached_target(self):
        colors = mx.array(np.eye(3, dtype="f")[np.arange(8) % 3])
        mask = mx.broadcast_to(colors, (1, 8, 8, 3))
        half = mx.zeros((1, 4, 4, 7))
        full = mx.ones((1, 8, 8, 5))
        y = (half, full)
        np.testing.assert_allclose(np.asarray(feature_errors(y, y, mask)), 0, atol=1e-6)
        for index in range(2):
            x = list(y)
            x[index] = mx.random.normal(y[index].shape)
            terms = feature_errors(x, y, mask)
            self.assertGreater(float(terms[0, index]), 0.0)
            self.assertAlmostEqual(float(terms[0, 1 - index]), 0.0, places=6)
        gradient = mx.grad(
            lambda t: mx.sum(feature_errors((half + 1, full), (t, full), mask))
        )(half)
        self.assertEqual(float(mx.max(mx.abs(gradient))), 0.0)
        with self.assertRaises(ValueError):
            feature_errors(y, y[::-1], mask)

    def test_both_fold_arms_receive_moved_features(self):
        z = np.zeros((12, 12, 64), "f")
        field = np.arange(8 * 8, dtype="f").reshape((1, 8, 8, 1))
        state = Cache(Source(z, None, None), mx.array(field))

        def observe(x, q):
            np.testing.assert_array_equal(
                np.asarray(x), field.take(np.arange(8) - 3, axis=2, mode="clip")
            )
            return mx.zeros((1, 12, 12, 64))

        with patch("qwen_image21_phase_carry_bench.move", return_value=(z + 1, z + 1)):
            for method in ("fold_features", "fold_rgb"):
                correct(
                    state, 3, 0, None, None, (None, None, np.zeros(0)), method, observe
                )

    def test_controls_bind_labels_and_initial_validation(self):
        before = {
            k: 1
            for k in (
                "object",
                "contour",
                "background",
                "global",
                "amplitude",
                "phase",
                "half",
                "final",
                "latent",
            )
        }
        a = dict(
            initial="init",
            feature_targets_sha256="labels",
            teacher_sha256="teacher",
            seed=719,
            epochs=4,
            before=before,
        )
        init = {"sha256": "init"}
        verify_fold_pair(a, a, init)
        for wrong in (
            dict(feature_targets_sha256="changed"),
            dict(before=dict(before, half=0)),
            dict(initial="wrong"),
        ):
            with self.assertRaises(ValueError):
                verify_fold_pair(a, dict(a, **wrong), init)

    def test_targets_bind_labels_and_latents(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            d = root / "qwen"
            d.mkdir()
            rows = []
            items = []
            labels = np.zeros((48, 1, 1, 3), dtype="f")
            for i in [*range(40), *range(72, 80)]:
                key = f"c{i:03d}_0"
                path = d / (key + ".f32")
                np.zeros((12, 12, 64), "f").tofile(path)
                rows.append(
                    dict(identity=i, key=key, split="train" if i < 40 else "val")
                )
                items.append(
                    dict(key=key, rgb=label_hash(labels[0]), latent=digest(path))
                )
            (root / "rows.json").write_text(json.dumps(rows))
            (d / "targets.json").write_text(json.dumps(items))
            self.assertEqual(
                targets(root, "qwen", root, labels)[0].shape, (48, 12, 12, 64)
            )
            with self.assertRaises(ValueError):
                targets(root, "qwen", root, labels + 1)
            path.write_bytes(b"broken")
            with self.assertRaises(ValueError):
                targets(root, "qwen", root, labels)


if __name__ == "__main__":
    unittest.main()
