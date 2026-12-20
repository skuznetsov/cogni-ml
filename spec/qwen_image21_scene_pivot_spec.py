"""Counterexamples for local motion and retrieval in the wrist probe."""

import unittest

import numpy as np

from qwen_image21_scene_draft import LOCAL, inverse_flow
from qwen_image21_scene_pivot import hinge, commands


class PivotSpec(unittest.TestCase):
    def test_crease_and_protected_fingers(self):
        for side in (-1, 1):
            for angle in (0, -34, 20):
                hard, band = hinge(LOCAL, angle, side)
                target = inverse_flow(LOCAL, angle, side)
                np.testing.assert_array_equal(hard[~band], target[~band])
                if angle:
                    self.assertGreater(np.abs(hard - target).max(), 1)
                    self.assertFalse(band[32, 32 + side * 12])
                else:
                    self.assertFalse(hard.any())

    def test_only_registration_goes_to_inference(self):
        test = commands()
        self.assertEqual(len(test), 68)
        self.assertTrue(
            all(set(r) == {"id", "key", "angle", "palm", "elbow"} for r in test)
        )

    def test_local_predictor_cannot_deform_remote_fingers(self):
        from types import SimpleNamespace
        from qwen_image21_scene_pivot_joint import predict
        import torch

        def maximal(x):
            return torch.ones(1, 2, 32, 32), None

        for side in (-1, 1):
            view = SimpleNamespace(
                grid=LOCAL,
                side=side,
                palm=np.array([side * 14, 3]),
                features=np.zeros((64, 64, 4)),
                mask=np.ones((64, 64)),
                y=slice(None),
                x=slice(None),
            )
            pivot = np.array([2, -3], np.float32)
            for angle in (0, 34, -20):
                flow = predict(maximal, view, angle, pivot)
                hard, band = hinge(LOCAL - pivot, angle, side)
                np.testing.assert_array_equal(flow[~band], hard[~band])
                self.assertEqual(bool(np.any(flow - hard)), bool(angle))

    def test_query_requires_training_cuffs(self):
        from qwen_image21_scene_pivot_query import labels
        from qwen_image21_scene_pivot_net import TRAIN_IDS

        for ids in (TRAIN_IDS[:-1] + ("ninja22_018",), TRAIN_IDS + (TRAIN_IDS[0],)):
            with self.assertRaises(ValueError):
                labels(ids, np.zeros((len(ids), 2)))

    def test_ridge_follows_content_and_rejects_flat_map(self):
        from qwen_image21_scene_pivot_query import point, readout, OFFSETS, standardize

        x = np.zeros((3, 64, 4), np.float32)
        y = np.zeros((3, 64), np.float32)
        for i, j in enumerate((28, 29, 36)):
            x[i, j, 2] = 1
            y[i, j] = 1
        w = readout(x, y)
        probe = np.zeros((64, 4), np.float32)
        for pos in (6, 22, 43):
            probe.fill(0)
            probe[pos, 2] = 1
            s = standardize(probe @ w)
            np.testing.assert_allclose(point(s, [0, 0]), OFFSETS[pos], atol=1e-4)
        for arr in (np.zeros(64), np.full(64, np.nan)):
            with self.assertRaisesRegex(ValueError, "uninformative"):
                point(arr, [0, 0])

    def test_shift_and_mirror_restore_global_candidate_order(self):
        from qwen_image21_scene_pivot_query import GRID, tokens
        from tempfile import TemporaryDirectory
        from pathlib import Path

        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            y, x = np.indices((16, 16))
            for shift in (0, 8):
                for mirror in (False, True):
                    # Each channel stores the physical grid cell it came from.
                    a = (y - shift // 4) * 16 + (15 - x if mirror else x) + shift // 4
                    np.broadcast_to(a.astype("<f4")[..., None], (16, 16, 4096)).tofile(
                        folder / "a.layer3.qr.f32"
                    )
                    rec = dict(id="a", center=[shift, -shift], mirror=mirror)
                    value = tokens(folder, rec, [0, 0], 3, "qr")
                    np.testing.assert_array_equal(
                        value[:, 0], GRID[:, 1] * 16 + GRID[:, 0]
                    )
            with self.assertRaisesRegex(ValueError, "misaligned"):
                tokens(folder, rec, [1, 0], 3, "qr")

    def test_unused_views_are_disjoint(self):
        from qwen_image21_scene_pivot import registrations
        from qwen_image21_scene_pivot_direction import extra

        base = {r["id"] for r in registrations()}
        future = {r[0] for r in extra()}
        self.assertFalse(base & future)
        self.assertEqual((len(base), len(extra()), len(future)), (24, 19, 14))

    def test_direction_uses_arm_axis_not_screen_horizontal(self):
        from qwen_image21_scene_pivot_direction import alignment

        arm = dict(elbow=[10, 10], palm=[9, 30])
        self.assertLess(alignment(arm, [0, 0], [-1, -2])["along"], 0)
        self.assertGreater(alignment(arm, [0, 0], [1, 2])["along"], 0)
        self.assertEqual(alignment(arm, [0, 0], [0, 0])["cosine"], 0)
        with self.assertRaisesRegex(ValueError, "zero-length"):
            alignment(dict(elbow=[0, 0], palm=[0, 0]), [1, 2], [1, 3])
