"""Spatial, support and identity controls for the offline print probe."""

import unittest

import cv2
import numpy as np

from scene_print_field import edits, eroded, midpoint, spots, write_features, write_latent
from scene_print_packed import _grid
from scene_print_transport import move


class FieldSpec(unittest.TestCase):
    def test_shape_and_local_pitch(self):
        y, x = np.indices((64, 64))
        ink = (((x - 14) / 3) ** 2 + ((y - 28) / 4) ** 2 <= 1) | (
            ((x - 35) / 5) ** 2 + ((y - 30) / 4) ** 2 <= 1
        )
        cloth = np.ones_like(ink)
        dots, edges, ops = edits(ink.astype("f"), cloth)
        self.assertEqual(len(dots), 2)
        self.assertEqual(len(edges), 1)
        self.assertGreater(dots[1, 2], dots[0, 2])
        self.assertLess(midpoint(*dots)[0], midpoint(*dots, False)[0])
        self.assertGreater(ops["denser"][29, 24], 0)
        self.assertTrue((ops["sparser"] <= 0).all())
        self.assertFalse(np.any(ops["sparser"][~ink]))

    def test_hole_excludes_entire_convolution_footprint(self):
        cloth = np.ones((64, 64), bool)
        cloth[23:30, 30:40] = False
        cloth[:10] = False
        before = np.zeros((64, 64, 2), np.float32)
        delta = np.ones((64, 64), np.float32)
        writer = np.ones((49, 2), np.float32)
        out, active = write_features(before, cloth, delta, writer)
        np.testing.assert_array_equal(active, eroded(cloth))
        projected = cv2.filter2D(out, -1, np.ones((3, 3), np.float32))
        self.assertGreater(projected.sum(), 0)
        self.assertFalse(projected[~cloth].any())
        same, _ = write_features(before, cloth, delta * 0, writer)
        self.assertEqual(before.tobytes(), same.tobytes())

    def test_packed_writer_preserves_inactive_cells(self):
        for width, side in ((64, 16), (128, 8)):
            z = np.zeros((1024, width), np.float32)
            mask = np.zeros((512, 512), bool)
            mask[96:208, 96:208] = True
            delta = np.zeros_like(mask, dtype="f")
            delta[132, 132] = 1
            writer = np.ones(((side + 4) ** 2, _grid(z).shape[-1]), np.float32)
            out = write_latent(z, mask, delta, writer)
            grid = _grid(out)
            self.assertTrue((grid[132 // side, 132 // side] == 1).all())
            self.assertEqual(int(np.count_nonzero(grid)), grid.shape[-1])
            self.assertFalse(z.any())

    def test_no_pattern_does_not_invent_dots(self):
        f = np.ones((48, 48, 16), np.float32)
        empty = np.zeros((48, 48), np.float32)
        for mode in ("larger", "sparser", "denser"):
            result, _ = move(f, empty, empty == 0, mode)
            self.assertEqual(f.tobytes(), result.tobytes())
        with self.assertRaises(ValueError):
            spots(empty + np.nan, empty == 0)
