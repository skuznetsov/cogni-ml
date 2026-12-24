"""Tests for reference-free registration, drape separation and signed interventions."""

from unittest import TestCase

import numpy as np

from scene_bodice_fixtures import render, texture, upper_crop
from scene_bodice_probe import patches
from scene_drape_fixtures import LIP, perturbations, photograph, pose, pull
from scene_drape_probe import absolute_cutoff, components, geometry, registered, reversal_metrics


TOPS = [[96, 160], [240, 160], [400, 160]]


class CameraTest(TestCase):
    def test_identity_is_old_window_for_both_packings(self):
        for channels in (64, 128):
            z = np.random.default_rng(1).normal(size=(1024, channels)).astype("f")
            np.testing.assert_array_equal(registered(z, pose(TOPS, 0)), patches(z, TOPS))

    def test_recover_canonical_grid_from_projected_points_only(self):
        # Project the coordinate field of the camera plane back into scene axes.
        y, x = np.mgrid[8:512:16, 8:512:16]
        z = np.stack([x, y], axis=-1).reshape(1024, 2)
        standard = patches(z, TOPS)
        for angle in [-8, 7]:
            pts = pose(TOPS, angle)
            measured = registered(z, pts)
            expected = np.array(pose(standard.reshape(-1, 2), angle)).reshape(3, 24, 2)
            np.testing.assert_allclose(measured, expected, atol=5e-5)
            np.testing.assert_array_equal(registered(z, pts[::-1]), measured[::-1])
        with self.assertRaisesRegex(ValueError, "Non-collinear"):
            registered(z, [[96, 160], [240, 166], [400, 160]])
        with self.assertRaisesRegex(ValueError, "outside"):
            registered(z, [[4, 160], [240, 160], [400, 160]])

    def test_unseen_angles_and_magnitudes_do_not_enter_training(self):
        tr, te = [perturbations(group, np.random.default_rng(14)) for group in ("train", "test")]
        for i in (0, 1):
            self.assertFalse(set(np.abs(tr[i]).flat) & set(np.abs(te[i]).flat))
        for bends, angles in (tr, te):
            self.assertEqual((12, 3), np.asarray(bends).shape)
            self.assertEqual(6, sum(a > 0 for a in angles))
            self.assertGreater(len(set(map(tuple, bends))), 5)

    def test_no_skirt_or_route_leak_when_hidden(self):
        bg = texture("brick")
        for angle in (0, 8, -8):
            obs = [
                photograph("wrap", bg, truth, [5, -7, 9], angle, True)
                for truth in ([-1, 0, 1], [1, -1, 2], [0, 1, -1], [2, 1, 0])
            ]
            for p in obs:
                np.testing.assert_array_equal(p, obs[0])
                np.testing.assert_array_equal(p, upper_crop(p))
        with self.assertRaises(ValueError):
            photograph("wrap", bg, [0, 1, 2], [1, 1, 1], 9)

    def test_scalar_sway_replays_and_only_target_changes(self):
        bg = texture("brick")
        actual = render("wrap", bg, [0, 1, 2], "hidden", 8)
        duplicate = render("wrap", bg, [0, 1, 2], "hidden", (8, 8, 8))
        np.testing.assert_array_equal(actual, duplicate)
        moved = render("wrap", bg, [0, 1, 2], "hidden", (8, -8, 8))
        ys, xs = np.where(np.any(actual != moved, axis=-1))
        self.assertGreater(len(ys), 0)
        self.assertTrue(np.all((xs > 190) & (xs < 290) & (ys > 160) & (ys < 192)))

    def test_cancellation_preserves_endpoint_and_changes_curvature(self):
        bg = texture("tile")
        pair = [
            render(
                "boat", bg, [0, 1, 2], "hidden", (0, -s * 8, 0), route_dx=[-16, s * 8 / LIP, -16]
            )
            for s in (-1, 1)
        ]
        np.testing.assert_array_equal(pair[0][191:], pair[1][191:])
        self.assertFalse(np.array_equal(pair[0][170:185], pair[1][170:185]))


class DecompositionTest(TestCase):
    def test_signed_target_is_route_component_in_garment_coordinates(self):
        c = dict(cut="wrap", truth=[1, -1, 0], roll=8, drift=[-9, 9, 5])
        np.testing.assert_allclose(pull(c), LIP * np.array([176, 0, -288]))
        np.testing.assert_array_equal(pull(c), pull(dict(c, roll=-8, drift=[3, 4, 5])))

    def test_scalar_centering_and_local_residual_differ(self):
        t = np.array([2.0, 0.0, 14.0])
        for d in (np.array([8, 8, 8]), np.array([8, -6, 5])):
            comp = components(np.stack([t + d, d], axis=-1))
            np.testing.assert_allclose(comp["relative"], t)
            np.testing.assert_allclose(comp["common"], t + d - d.mean())
            np.testing.assert_allclose(comp["centered"], t + d - (t + d).mean())
            self.assertGreater(np.max(np.abs(t - comp["centered"])), 1)

    def test_inference_never_reads_test_geometry_or_truth(self):
        train = {"fit": dict(cut="wrap", truth=[1, -1, 0], drift=[1, 2, 3])}
        rows = [("9017", "fit"), ("35161", "no_labels")]
        k = np.eye(6)
        k[:3, 3:] = k[3:, :3] = np.eye(3)
        pred = geometry(k, rows, [0], [1], train)
        self.assertEqual(pred.shape, (1, 3, 2))
        self.assertGreater(components(pred)["relative"][0, 0], 0)
        self.assertLess(components(pred)["relative"][0, 2], 0)
        with self.assertRaisesRegex(ValueError, "Overlapping"):
            geometry(k, rows, [0], [0], train)

    def test_residual_equals_direct_signed_fit(self):
        rng = np.random.default_rng(507)
        x = rng.normal(size=(12, 14))
        kernel = x @ x.T / 14
        rows = [("clean", str(i)) for i in range(4)]
        train = {
            str(i): dict(cut="wrap", truth=truth, drift=drift)
            for i, (truth, drift) in enumerate(
                [([-1, 1, 0], [8, -9, 1]), ([0, -1, 2], [-7, 8, 5]), ([2, 0, 1], [0, 0, 0])]
            )
        }
        two = geometry(kernel, rows, [0, 1, 2], [3], train)
        # Zero nuisance targets make the first regression a direct signed fit.
        direct = geometry(
            kernel, rows, [0, 1, 2], [3], {k: dict(v, drift=[0, 0, 0]) for k, v in train.items()}
        )
        np.testing.assert_allclose(components(two)["relative"], direct[..., 0], atol=1e-10)
        self.assertGreater(np.abs(two[..., 1]).max(), 0.1)

    def test_absolute_cutoff_differs_from_runner_up_gap(self):
        scores = np.array([[-1.0, -2.0, -5.0], [-3.0, -9.0, -19.0]])
        self.assertEqual(absolute_cutoff(scores, [0, -1]), 2.0)
        with self.assertRaises(ValueError):
            absolute_cutoff(scores, [0, 1])

    def test_pair_order_is_weaker_than_sign_recovery(self):
        cases, rev = {}, {"9017": {}}
        for name in ("small", "large", "cancel"):
            for sign in (-1, 1):
                k = name + ("-pos" if sign > 0 else "-neg")
                cases[k] = dict(pair=name, index=1, signed=sign * 3, mode=name)
                rev["9017"][k] = [[0, 0], [10 + sign * 3, 0], [3, 0]]
        for m in reversal_metrics(cases, rev, ["9017"]).values():
            self.assertEqual(m["ordered"], 1)
            self.assertEqual(m["both_signs"], 0)
            self.assertEqual(m["median_gain"], 1)
            self.assertEqual(m["spill"], 0)
