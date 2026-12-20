"""Discriminating controls for the local bend correction study."""

import unittest

import numpy as np

import qwen_image21_scene_bend_residual as r
from qwen_image21_scene_bend_depth import GRID, rigs


class BendResidualSpec(unittest.TestCase):
    def test_split_is_by_video(self):
        for test in ("21", "22"):
            keys = r.training_keys(test)
            self.assertGreater(len(keys), 15)
            self.assertFalse(set(keys) & set(rigs()))
            self.assertTrue(all(k[5:7] != test for k in keys))

    def test_old_hand_guard(self):
        for key, rig in rigs().items():
            for d in (45, 90, 120):
                mask = r.allowed(rig, d)
                for field, radius in [("shoulder", 7), ("body", 12)]:
                    disk = r.norm(GRID - rig[field]) <= radius
                    self.assertFalse(
                        r.ndi.binary_dilation(mask, structure=np.ones((3, 3)))[
                            disk
                        ].any()
                    )
                target = rig["targets"][str(d)]
                self.assertFalse(mask[r.norm(GRID - target) <= 9].any())

    def test_teacher_has_no_flat_pose_bias(self):
        x = np.linspace(-12, 12, 100)
        y = np.zeros(100)
        self.assertTrue(np.all(r.buckle(x, y, 0, 32) == 0))
        self.assertGreater(np.ptp(r.buckle(x, y, 1, 32)), 15)

    def test_predictor_rejects_heldout_video(self):
        self.assertRaises(ValueError, r.training_keys, "42")

    def test_perpendicular_thumb_requires_connected_dark_support(self):
        rig = dict(
            palm=[100, 100],
            elbow=[65, 100],
            shoulder=[35, 100],
            body=[32, 140],
            targets={"90": [65, 65]},
        )
        mask = r.norm(GRID - rig["palm"]) <= 7
        gray = np.full((192, 192), 180.0, dtype="f")
        gray[mask] = 35
        gray[78:100, 99:102] = 35
        gray[118:123, 102:106] = 35
        cloth, hole = r.regions(rig, 90, mask, GRID, gray, gray)
        self.assertTrue(hole[78, 100])
        self.assertFalse(hole[120, 103])
        self.assertFalse((cloth & hole).any())

    def test_alpha_orthogonal_crease(self):
        rng = np.random.default_rng(17)
        out = rng.normal(size=(4, 32, 3, 3))
        dc = rng.normal(size=32)
        direction = r.sleeve_direction(rng.normal(size=(300, 32)), (out, dc, 0))
        np.testing.assert_allclose(direction @ out[3].reshape(32, -1), 0, atol=1e-6)
        self.assertAlmostEqual(direction @ dc, 1.0, places=6)

    def test_quadratic_loss_and_sparse_guards(self):
        import tempfile
        from pathlib import Path
        from qwen_image21_scene_bend_residual_score import check_delta

        mix = r.torch.tensor([0.0, 0.5, 1.0])
        costs = r.torch.tensor([[0.0] * 9 + [9.0, 1.0, -3.0]] * 3)
        np.testing.assert_allclose(r.plate_loss(mix, costs).numpy(), [9, 1, 1])
        rig = rigs()["ninja21_048"]
        with tempfile.TemporaryDirectory() as root:
            f = Path(root) / "case"
            blank = np.zeros((192, 192, 4), "u1")
            delta = np.zeros((192, 192, 3), "f")
            delta[109, 130, 0] = 1
            r.save_delta(f.parent, f.name, delta)
            im = blank.copy()
            im[110, 131, 0] = 1
            self.assertEqual(check_delta(f, 3, blank, im, rig, 90), 1)
            im[109, 128, 0] = 1
            with self.assertRaisesRegex(ValueError, "nonlocal residual"):
                check_delta(f, 3, blank, im, rig, 90)
            delta[0, 0, 0] = 1
            r.save_delta(f.parent, f.name, delta)
            with self.assertRaisesRegex(ValueError, "nonlocal sparse"):
                check_delta(f, 3, blank, blank, rig, 90)
