"""Treatment isolation, ambiguity and one-frame reference controls."""

from unittest import TestCase

import numpy as np
import torch

from scene_bodice_fixtures import CUTS, texture
from scene_drape_fixtures import LIP, photograph, pose
from scene_neutral_fixtures import upstream
from scene_neutral_probe import (
    above,
    context,
    context_inputs,
    fit_reference,
    lower_bound,
    permute_held,
    reference,
    replay_prior,
)


class MaskTest(TestCase):
    def test_treatment_removed_before_encoding_at_extreme_roll(self):
        for angle in (-8, 0, 8):
            cut = "wrap"
            tops = pose([[x, 160] for x in CUTS[cut][0]], angle)
            bg = texture("brick")
            a, b = [
                photograph(
                    cut,
                    bg,
                    [0, 1, 2],
                    [9 * v, 5, 7],
                    angle,
                    route_dx=np.array([v * 8, 0, 0]) / LIP,
                    quintic=True,
                )
                for v in (-1, 1)
            ]
            self.assertFalse(np.array_equal(a[:256], b[:256]))
            self.assertFalse(np.array_equal(a[256:], b[256:]))
            up = upstream(a, tops)
            np.testing.assert_array_equal(up, upstream(b, tops))
            np.testing.assert_array_equal(up[:256], up[256:][::-1])
            np.testing.assert_array_equal(up[:100], a[:100])
            self.assertTrue((up[192:320] == 127).all())
            np.testing.assert_allclose(above(tops), pose([[x, 128] for x in CUTS[cut][0]], angle))

    def test_permuting_test_labels_cannot_change_training_or_other_views(self):
        old = {k: dict(split="test", condition="both") for k in "abc"}
        meta = dict(
            upper=dict(a="x", b="x", c="y", train="x"), neutral=dict(a=1, b=2, c=3, train=4)
        )
        altered, n = permute_held(meta, old)
        self.assertEqual(n, 2)
        self.assertEqual(altered["neutral"], dict(a=2, b=1, c=3, train=4))
        self.assertEqual(meta["neutral"]["a"], 1)
        with self.assertRaises(ValueError):
            permute_held(meta, old | {"train": dict(split="train")})

    def test_same_context_different_neutral(self):
        t = [[96, 160], [240, 160], [400, 160]]
        old = {
            k: dict(tops=t, condition="both", split="test", drift=d)
            for k, d in [("a", [3, 0, 0]), ("b", [-3, 0, 0])]
        }
        floor = lower_bound({"upper": {"a": "same", "b": "same"}}, old)
        self.assertEqual(floor["floor"], 1.0)
        self.assertEqual(floor["ambiguous"], 1)


class ReferenceTest(TestCase):
    def setUp(self):
        self.tops = [[96, 160], [240, 160], [400, 160]]
        self.inputs = {k: (k, self.tops) for k in ("a", "b")}
        self.meta = {
            "upper": {"a": "top", "b": "top"},
            "blank": "blank",
            "neutral": {"a": "secret"},
        }

    def test_independent_noise_and_blank(self):
        rows = [("9017", "a"), ("clean", "b")]
        near, far, separate = context_inputs(self.meta, self.inputs, rows, "separate")
        self.assertNotEqual(separate[0], rows[0])
        self.assertEqual(separate[1], rows[1])
        self.assertEqual(near["a"][0], "top")
        self.assertEqual(far["b"][0], "top")
        near, _, same = context_inputs(self.meta, self.inputs, rows, "blank")
        self.assertEqual(near["a"][0], "blank")
        self.assertEqual(same, rows)
        with self.assertRaises(ValueError):
            context_inputs(self.meta, self.inputs, rows, "neutral")

    def test_context_never_needs_observation_or_zero_target(self):
        fields = {"top": np.random.default_rng(123).standard_normal((1024, 4), dtype=np.float32)}
        rows = [("9017", "a"), ("9017", "b"), ("35161", "a")]

        def project(x):
            return torch.tensor(x[:, :7])

        z = context(fields, self.meta, self.inputs, rows, "upper", project)
        self.assertTrue(torch.equal(z[:3], z[3:6]))
        self.assertFalse(torch.equal(z[:3], z[-3:]))
        alone = context(fields, self.meta, self.inputs, rows[1:2], "upper", project)
        torch.testing.assert_close(alone, z[3:6])

    def test_learning_improves_over_constant_on_known_conditional_map(self):
        rng = torch.Generator().manual_seed(923)
        x = torch.randn(200, 8, generator=rng)
        y = x[:, :4] + 0.5 * x[:, 4:]
        state = fit_reference(x[:150], y[:150], np.zeros(150), epochs=60)
        est, _ = reference(x[150:], state)
        baseline, _ = reference(x[150:], state, constant=True)
        self.assertLess((y[150:] - est).square().mean(), 0.1 * (y[150:] - baseline).square().mean())
        for i in (0, 13):
            solo, _ = reference(x[150 + i : 151 + i], state)
            torch.testing.assert_close(solo, est[i : i + 1])

    def test_archived_comparison_detects_changed_predictions(self):
        out = {k: {"9017": {}} for k in ("predictions", "novel", "curve_reversals", "reversals")}
        out["thresholds"] = {"9017": 1}
        out["reversals"]["9017"]["a"] = [1, 2, 3]
        replay_prior(out, "9017", ["a"], [[1, 2, 3]], 1)
        with self.assertRaises(ValueError):
            replay_prior(out, "9017", ["a"], [[1, 2, 4]], 1)
