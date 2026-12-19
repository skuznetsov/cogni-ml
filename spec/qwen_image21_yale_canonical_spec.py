"""Guards for the grouped Yale experiment and its single-view readouts."""
from pathlib import Path
import sys
import unittest

import mlx.core as mx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from qwen_image21_apply_yale_relight import infer
from qwen_image21_yale_code_probe import structure, angle_probe, reference_indices
from qwen_image21_yale_canonical import group_schedule, group_loss
from qwen_image21_yale_relight import CanonicalRelight, Relight


class GroupSpec(unittest.TestCase):
    def test_balanced_complete_blocks(self):
        schedule = group_schedule(8461, 2, 3)
        self.assertEqual(schedule.shape, (174, 31))
        np.testing.assert_array_equal(schedule, group_schedule(8461, 2, 3))
        for epoch in schedule.reshape(-1, 3, 31):
            np.testing.assert_array_equal(np.sort(epoch[:, 0]), np.arange(3))
        for person in range(3):
            draws = schedule[schedule[:, 0] == person, 1:]
            for row in draws:
                np.testing.assert_array_equal(np.sort(row), np.arange(30))
            for i, column in enumerate(draws.T):
                expected = np.full(30, 2)
                expected[i] = 0
                np.testing.assert_array_equal(np.bincount(column, minlength=30), expected)

    def test_group_loss_needs_a_common_code_and_the_right_target(self):
        x = mx.array(np.arange(30, dtype=np.float32).reshape(30, 1, 1, 1))
        avg = mx.broadcast_to(mx.mean(x, axis=0), x.shape)
        angles = mx.zeros((30, 2))
        w = mx.ones((1, 1, 1, 1))

        def loss(c, p):
            return group_loss(c, p, angles, x, angles, w).item()

        self.assertLess(loss(avg, x), loss(x, x))
        self.assertLess(loss(avg, x), loss(avg, avg))
        self.assertLess(loss(avg, x), loss(avg + 1, x))

    def test_invariance_alone_cannot_reject_a_collapsed_code(self):
        x = np.arange(24, dtype=np.float32).reshape(3, 4, 2)
        mean = np.broadcast_to(x.mean(axis=1, keepdims=True), x.shape)
        good = structure(mean, x)
        bad = structure(np.zeros_like(x), x)
        self.assertEqual(good["within_rms"], bad["within_rms"])
        self.assertAlmostEqual(good["identity_gain"], 1)
        self.assertEqual(bad["identity_gain"], 0)
        self.assertGreater(bad["mean_error_rms"], 0)

    def test_reference_panel_excludes_all_targets_and_opposites(self):
        targets = [(a, 0) for a in (-3, -2, -1, 1, 2, 3)]
        lights = targets + [(a, 10) for a in range(24)]
        self.assertEqual(reference_indices(lights, targets), list(range(6, 30)))
        with self.assertRaises(ValueError):
            reference_indices(lights[:-1] + [lights[0]], targets)

    def test_probe_detects_a_small_linear_light_leak(self):
        angles = np.array([[-1, -1], [1, -1], [-1, 1], [1, 1]], np.float32)
        fields = [np.tile(angles[None], (n, 1, 1)) for n in (3, 1, 2)]
        self.assertGreater(angle_probe([x * 0.01 for x in fields], angles)["test_r2"], 0.99)
        self.assertAlmostEqual(angle_probe([x * 0 for x in fields], angles)["test_r2"], 0)

    def test_one_code_is_independent_of_other_views(self):
        model = CanonicalRelight(4, width=12, depth=2)
        x = mx.random.normal((30, 12, 12, 4))
        changed = mx.concatenate([x[:1], -x[1:]])
        np.testing.assert_array_equal(np.asarray(model.analyze(x)[0][0]),
                                      np.asarray(model.analyze(changed)[0][0]))

    def test_same_light_drift_is_audited_only_for_direct_reconstruction(self):
        model = CanonicalRelight(4, width=12, depth=2)
        stats = dict(mean=np.zeros(4, np.float32), std=np.ones(4, np.float32))
        source = np.ones((2, 12, 12, 4), np.float32)
        target = [[-35, 15], [35, 15]]
        audit = {}
        infer(model, stats, source, target, audit)
        self.assertGreater(audit["same_angle_nonzero"], 0)
        self.assertGreater(audit["same_angle_standardized_rmse"], 0)
        model.readout = "delta"
        infer(model, stats, source, target, audit)
        self.assertEqual(audit["same_angle_nonzero"], 0)
        self.assertEqual(audit["same_angle_standardized_rmse"], 0)
        with self.assertRaisesRegex(ValueError, "Same-light identity"):
            infer(lambda x, t: (mx.ones_like(x), t), stats, source, target)

    def test_direct_output_and_response_difference(self):
        model = CanonicalRelight(4, width=12, depth=2)
        x = mx.random.normal((3, 12, 12, 4))
        t = mx.array([[0.4, 0.1]] * 3)
        code, source = model.analyze(x)
        self.assertEqual(code.shape, x.shape)
        delta, _ = model(x, t)
        np.testing.assert_allclose(np.asarray(x + delta), np.asarray(model.render(code, t)), atol=1e-6)
        self.assertGreater(np.count_nonzero(np.asarray(model(x, source)[0])), 0)
        model.readout = "delta"
        np.testing.assert_array_equal(np.asarray(model(x, source)[0]), 0)
        self.assertGreater(np.count_nonzero(np.asarray(model(x, t)[0])), 0)
        with self.assertRaises(ValueError):
            Relight.from_metadata(4, dict(architecture="canonical", readout="invalid"))


if __name__ == "__main__":
    unittest.main()
