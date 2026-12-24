"""Adversarial checks for single-frame signed displacement and zero calibration."""

from unittest import TestCase

import numpy as np
import torch

from scene_bodice_fixtures import texture
from scene_drape_fixtures import LIP, photograph
from scene_pull_fixtures import triples
from scene_pull_probe import (
    direction,
    fit_head,
    invariant_loss,
    linear_head,
    objective,
    observed,
    predict,
    projection,
    score,
    select,
)


class FixtureTest(TestCase):
    def test_balanced_interventions_per_waist(self):
        groups = list(triples(np.random.default_rng(791)))
        self.assertEqual(sum(group[1] for group in groups), 6)
        permutations = set()
        for angle, fixed, signed, drift in groups:
            self.assertLessEqual(abs(angle), 6)
            a = np.array(signed)
            self.assertTrue(((a == 0).sum(0) == 1).all())
            self.assertTrue((a.sum(0) == 0).all())
            z = drift + a if fixed else np.array(drift)
            np.testing.assert_array_equal(z[0], z[1])
            np.testing.assert_array_equal(z[1], z[2])
            permutations.update(map(tuple, np.sign(a).T))
        self.assertEqual(len(permutations), 6)

    def test_attached_aligned_and_free_have_identical_observations(self):
        bg = texture("wood")
        a, b = [photograph("halter", bg, t, [4, -6, 2], 6) for t in ([0, 1, 2], [0, -1, 2])]
        np.testing.assert_array_equal(a, b)

    def test_fixed_edge_reversals_change_only_one_interior(self):
        bg = texture("tile")
        for novel in (True, False):
            views = [
                photograph(
                    "boat",
                    bg,
                    [0, 1, 2],
                    [2, 5 - v, 0],
                    0,
                    route_dx=np.array([0, v, 0]) / LIP,
                    quintic=novel,
                )
                for v in (-8, 0, 8)
            ]
            for a, b in zip(views, views[1:]):
                y, x = np.where((a[:256] != b[:256]).any(-1))
                self.assertGreater(len(y), 0)
                self.assertGreater(y.min(), 160)
                self.assertLess(y.max(), 191)
                self.assertGreater(x.min(), 200)
                self.assertLess(x.max(), 345)


class PullTest(TestCase):
    def test_pair_loss_has_an_unobservable_offset(self):
        y = torch.tensor([[-1.0, 0, 2], [0, 3, -2], [1, -3, 0]]).flatten()
        p = y + torch.tensor([5.0, -3.0, 1.0]).repeat(3)
        self.assertEqual(objective(p, y, "pair_only"), 0)
        self.assertGreater(objective(p, y, "anchored"), 0)
        self.assertEqual(objective(y, y, "anchored"), 0)
        with self.assertRaisesRegex(ValueError, "neutral"):
            objective(y, torch.ones_like(y), "anchored")

    def test_objectives_differ_and_equal_explicit_pairs(self):
        y = torch.tensor([[0.0, 1, 2], [-1, -1, 0], [1, 0, -2]])
        err = torch.tensor([[2.0, 0, 0], [1, -3, -1], [6, 2, 5]])
        expected = sum((err[i] - err[j]).square().mean() for i, j in ((0, 1), (0, 2), (1, 2))) / 9
        self.assertAlmostEqual(float(objective(y + err, y, "pair_only")), float(expected), places=5)
        anchored = objective(y + err, y, "anchored")
        self.assertAlmostEqual(
            float(anchored), float(expected + err[y == 0].square().mean()), places=5
        )
        self.assertNotAlmostEqual(float(anchored), float(objective(y + err, y, "direct")))

    def test_nuisance_loss_keeps_each_candidate_separate(self):
        x = torch.arange(6.0).reshape(2, 1, 3).repeat(1, 5, 1)
        self.assertEqual(invariant_loss(x), 0)
        x[1, 0, 0] += 2
        self.assertGreater(invariant_loss(x), 0)

    def test_projection_ignores_constant_appearance_in_paired_subspace(self):
        rng = np.random.default_rng(3)
        raw = rng.normal(size=(12, 3, 3, 9))
        offset = rng.normal(size=(12, 1, 3, 9))
        _, a = projection(raw.reshape(-1, 9), 4)
        _, b = projection((raw + offset).reshape(-1, 9), 4)
        np.testing.assert_allclose(
            np.abs(a / np.linalg.norm(a)), np.abs(b / np.linalg.norm(b)), atol=1e-10
        )
        with self.assertRaisesRegex(ValueError, "rank"):
            projection(np.zeros((9, 4)), 2)

    def test_frame_and_anchor_order_do_not_enter_features(self):
        rng = np.random.default_rng(513)
        tops = [[96, 160], [240, 160], [400, 160]]
        for dim in (64, 128):
            fields = {k: rng.normal(size=(1024, dim)).astype("f") for k in ("a", "b")}
            inputs = {"one": ("a", tops), "two": ("b", tops), "reverse": ("a", tops[::-1])}
            for seed in ("clean", "35161"):
                x = observed(fields, inputs, [(seed, "two"), (seed, "one"), (seed, "reverse")])
                single = observed(fields, inputs, [(seed, "one")])
                np.testing.assert_allclose(x[3:6], single, atol=1e-12)
                np.testing.assert_allclose(x[6:], single[::-1], atol=1e-12)

    def test_positive_signed_signal_and_absolute_gate(self):
        x = (
            torch.tensor([[-1.0, 0.0, 1.0], [0.0, 1.0, -1.0], [1.0, -1.0, 0.0]])
            .flatten()
            .repeat(8)[:, None]
        )
        y = x.numpy() * 8
        for head in (linear_head(x, y), fit_head(x, y, "anchored", epochs=50)):
            values = predict(head, x)
            self.assertLess(np.abs(values - y.reshape(-1, 3)).mean(), 1.5)
            self.assertEqual(select(values[0], 2.0, np.zeros(3))["pred"], 1)
        self.assertEqual(select(np.array([2.0, 4.0, 5.0]), 2.0, np.zeros(3))["pred"], -1)
        with self.assertRaisesRegex(ValueError, "Nonfinite"):
            select(np.array([np.nan, 0, 1]), 2.0, np.zeros(3))

    def test_reversal_order_is_not_sign_or_zero(self):
        extras, fresh = {}, {}
        table = {"reversals": {"9017": {}}, "curve_reversals": {"9017": {}}}
        for mode in ("small", "large", "cancel", "reverse"):
            for tag, x in (("neg", 3), ("pos", 19), ("zero", 11)):
                k = mode + "-" + tag
                if mode == "reverse":
                    fresh[k] = dict(mode=mode, index=0, group=mode)
                    table["curve_reversals"]["9017"][k] = [x, 0, 0]
                elif tag != "zero":
                    extras[k] = dict(mode=mode, index=0, pair=mode, signed=8)
                    table["reversals"]["9017"][k] = [x, 0, 0]
        m = direction(extras, fresh, table, ["9017"])["reverse"]
        self.assertEqual(
            (m["ordered"], m["monotonic"], m["both_signs"], m["both_and_neutral"]), (1, 1, 0, 0)
        )
        self.assertEqual(m["zero_mae"], 11)

    def test_no_free_candidate_is_a_real_control(self):
        cases = {
            k: dict(truth=t, signed=v, drift=[0, 0, 0])
            for k, t, v in (("a", [-1, 1, 2], [0, 1, 8]), ("b", [0, 1, 2], [-4, 2, 9]))
        }
        preds = {
            "9017": {k: select(np.array(c["signed"]), 1.0, np.zeros(3)) for k, c in cases.items()}
        }
        m = score(cases, preds, ["9017"], list(cases))
        self.assertEqual((m["forced"], m["exact"], m["false"], m["complete"]), (1, 1, 0, 1))
        self.assertEqual(m["all"], {"sign": 5, "n": 5})
