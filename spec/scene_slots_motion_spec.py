"""Controls for source-only routing, explicit depth and causal release."""

import unittest

import numpy as np

from ideogram46_scene_response import pack
from scene_gesture_motion import ContactField
from scene_slots_motion import Layers, OccludedPair, Slot, appearance, select, stroke
from scene_slots_probe import operators, positions


class MotionSlots(unittest.TestCase):
    def setUp(self):
        matrix = np.tile([[0.5, -0.125], [0.0, 0.75]], (32, 32, 1, 1))
        self.layers = Layers(
            ContactField(matrix, np.ones((32, 32), bool)),
            np.array([128, 128]),
            np.ones((32, 32)),
            np.array([1, 0]),
        )
        self.path = np.array(
            [[0, 128, 128], [0.1, 136, 130], [0.2, 148, 132], [0.5, 128, 128]]
        )

    def test_same_pixel_different_owners(self):
        field = self.layers.vectors(self.path, 0.2)
        self.assertEqual(field.shape, (32, 32, 3, 2))
        p = [[140, 138]] * 3
        np.testing.assert_array_equal(
            select(field, p, [0, 1, 2]), [[0, 0], [9.5, 3], [20, 4]]
        )
        np.testing.assert_array_equal(
            select(field, p, [2, 1, 0]), [[20, 4], [9.5, 3], [0, 0]]
        )

    def test_continuous_release_and_independent_future(self):
        f = self.layers.vectors
        np.testing.assert_array_equal(f(self.path, 0.2, 0.2), f(self.path, 0.2))
        np.testing.assert_array_equal(f(self.path, 0.1, 0.2), f(self.path[:2], 0.1))
        end = f(self.path, 0.5, 0.2)
        np.testing.assert_allclose(end[0, 0], [[0, 0], [0, 0], [37.25, 8.5]])
        new = f(self.path[:-1], 0.5, 0.2)
        np.testing.assert_array_equal(new[:, :, [0, 2]], end[:, :, [0, 2]])
        self.assertFalse(np.array_equal(new[:, :, 1], end[:, :, 1]))
        np.testing.assert_array_equal(f(self.path, 0.5), 0)
        np.testing.assert_array_equal(f(self.path, 0.5, 0)[:, :, 2], 0)

    def test_route_before_slot_lookup(self):
        xy = [[127, 128], [116, 128], [140, 128], [330, 238]]
        np.testing.assert_array_equal(self.layers.route(xy), [1, 2, 1, 0])
        self.assertEqual(self.layers.route(xy[1]), Slot.LOAD)
        self.assertEqual(self.layers.route([0, 0]), Slot.PIN)

    def test_stroke_is_an_ambiguous_projection(self):
        handles = [[140, 140], [190, 140]]
        p = [[150, 140], [150, 149], [140, 140], [139, 127]]
        np.testing.assert_array_equal(stroke(p, handles), [2, 0, 2, 0])
        np.testing.assert_array_equal(stroke(p, handles[::-1], 16), [2, 2, 2, 2])
        with self.assertRaises(ValueError):
            stroke(p, [p[0], p[0]])

    def test_surface_and_hidden_anchor_disagree_at_same_xy(self):
        h = [[104, 136], [168, 136]]
        f = self.layers.vectors(self.path, 0.2)
        for z in (
            None,
            np.random.default_rng(17).normal(size=(1024, 64)),
            np.random.default_rng(19).normal(size=(1024, 128)),
        ):
            pair = OccludedPair(h, z)
            np.testing.assert_array_equal(pair.visible([*h, pair.center]), [2, 2, 0])
            hidden, visible = pair.move(f, pair.center)
            np.testing.assert_array_equal(visible, pair.center)
            np.testing.assert_array_equal(hidden, pair.center + [20, 4])
            self.assertEqual(pair.visible([400, 400]), Slot.PIN)
        with self.assertRaises(ValueError):
            OccludedPair([[1, 2], [1, 2]], None)

    def test_native_sites_preserve_phase_and_axis(self):
        for size, width in ((32, 64), (64, 32)):
            field = np.zeros((size, size, width))
            field[8, 9, 0] = 1
            field[9, 8, 1] = 1
            packed = (
                pack(field).reshape(1024, 128)
                if size == 64
                else field.reshape(1024, 64)
            )
            sites = np.array([[9.5, 8.5], [8.5, 9.5]]) * 512 / size
            features = appearance(packed, sites)
            self.assertEqual(features.shape, (2, width))
            np.testing.assert_array_equal(features.argmax(1), [0, 1])
        with self.assertRaises(ValueError):
            appearance(np.ones((1024, 32)), [1, 1])

    def test_pool_is_spatial_not_channel_reduction(self):
        grid = np.random.default_rng(31).normal(size=(64, 64, 32))
        packed = pack(grid).reshape(1024, 128)
        expected = grid.reshape(32, 2, 32, 2, 32).mean((1, 3))
        expected -= expected.mean((0, 1))
        ref = expected[3, 7]
        np.testing.assert_allclose(
            appearance(packed, [120, 56], pool=True), ref / np.linalg.norm(ref)
        )
        with self.assertRaises(ValueError):
            appearance(np.ones((1024, 64)), [8, 8], pool=True)

    def test_exported_bases_match_an_unseen_drag_and_zero_velocity(self):
        xy = {"a": [148, 148], "b": [150, 150]}
        view = {"points": {k: {"xy": v} for k, v in xy.items()}}
        modes = {
            "owner": {"a": Slot.LOAD, "b": Slot.CARRIER},
            "hold": {"a": Slot.LOAD, "b": Slot.CARRIER},
            "swap": {"a": Slot.PIN, "b": Slot.LOAD},
        }
        basis = operators(view, self.layers, modes)
        for end in ([111.0, 160.0], [129.0, 140.0]):
            s = np.array([[0, 128, 128], [0.1, 129, 140], [0.2, *end]])
            truth = positions(self.layers, s, 0.2, 0.8, xy, modes)
            for name, mapping in basis.items():
                for j, op in enumerate(mapping.values()):
                    drag = s[-1, 1:] - s[0, 1:]
                    v = (s[-1, 1:] - s[-2, 1:]) / 0.1
                    np.testing.assert_allclose(
                        op["drag"] @ drag + 0.6 * (op["coast"] @ v),
                        truth[name][j],
                        atol=1e-12,
                    )

    def test_bad_inputs(self):
        f = self.layers.vectors
        for when, event in ((0.1, -0.1), (0.5, 0.3), (np.nan, None), (0.5, np.inf)):
            with self.assertRaises(ValueError):
                f(self.path, when, event)
        with self.assertRaises(ValueError):
            f(self.path + np.array([0, 1, 0]), 0.2)
        for p, slot in (
            ([-1, 1], 0),
            ([0, 512], 1),
            ([0, 1], -1),
            ([1, 1], 3),
            ([1, 1], 0.5),
            ([1, 1], [0, 1]),
        ):
            with self.assertRaises(ValueError):
                select(f(self.path, 0.1), p, slot)
