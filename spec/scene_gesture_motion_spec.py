"""Falsifiers for gesture history, contact, token ownership and inertia."""

import unittest

import numpy as np

from scene_gesture_motion import contact, launch, release, replay, trace


class GestureMotionTest(unittest.TestCase):
    def setUp(self):
        self.raw = np.zeros((5, 2, 32, 32))
        self.raw[0, 0] = self.raw[1, 1] = 0.5
        self.field = contact(self.raw, np.ones((32, 32)), [120, 347])
        self.events = [
            [0, 120, 347],
            [0.1, 125, 349],
            [0.2, 135, 353],
            [0.5, 210, 389],
            [1, 230, 400],
        ]
        self.probe = (21, 5)
        self.grip = (21, 7)

    def test_stop_is_not_an_impulse(self):
        v, _ = launch([[0, 0, 0], [0.1, 100, 100], [0.2, 100, 100]])
        np.testing.assert_allclose(v, 0)
        self.assertFalse(self.field.free[self.grip])
        self.assertTrue(self.field.free[self.probe])

    def test_speed_and_acceleration_units(self):
        v, a = launch(self.events[:3])
        np.testing.assert_allclose(v, [125, 50])
        np.testing.assert_allclose(a, [500, 200])
        np.testing.assert_allclose(
            launch(self.events[:3], acceleration=False)[0], [100, 40]
        )
        np.testing.assert_allclose(launch([[0, 1, 2], [0.1, 1, 10]])[0], [0, 80])
        np.testing.assert_allclose(launch([[0, 1, 2]])[0], 0)

    def test_time_rescale_and_matched_endpoint(self):
        s = np.array(self.events[:3])
        slower = s.copy()
        slower[:, 0] *= 0.5
        v, a = launch(s)
        u, b = launch(slower)
        np.testing.assert_allclose(u, 2 * v)
        np.testing.assert_allclose(b, 4 * a)
        np.testing.assert_allclose(
            replay(self.field, s, 1), replay(self.field, slower, 1)
        )
        self.assertFalse(
            np.allclose(
                replay(self.field, s, 1, 0.2), replay(self.field, slower, 1, 0.1)
            )
        )

    def test_no_future_and_no_snap_at_release(self):
        s = self.events
        for t in (0.1, 0.2):
            np.testing.assert_array_equal(
                replay(self.field, s, t, 0.2), replay(self.field, s, t)
            )
        ref = replay(self.field, s, 1, 0.2)
        cut = replay(self.field, s[:3], 1, 0.2)
        np.testing.assert_array_equal(ref[self.field.free], cut[self.field.free])
        np.testing.assert_array_equal(ref[self.grip], [110, 53])
        np.testing.assert_array_equal(cut[self.grip], [15, 6])
        np.testing.assert_array_equal(
            replay(self.field, s, 0.17, 0.2), replay(self.field, s[:2], 0.17)
        )
        flight = release(self.field, s[:3])
        np.testing.assert_allclose(
            flight.at(0.6) - flight.origin, 0.4 * flight.velocity
        )
        with self.assertRaises(ValueError):
            flight.at(0.1)

    def test_matrix_orientation_and_bad_data(self):
        raw = self.raw.copy()
        raw[0, 1] = 2
        raw[1, 0] = -1
        f = contact(raw, np.zeros((32, 32)), [120, 347])
        np.testing.assert_allclose(
            f.motion([1, 2])[self.probe], np.exp(-0.125) * np.array([-1.5, 3])
        )
        self.assertFalse(f.free.any())
        for s in (
            [],
            [[0, 1, 1], [0, 1, 2]],
            [[0, 1, float("nan")]],
            [[1, 2, 3]],
            [[0, 1]],
        ):
            with self.assertRaises(ValueError):
                trace(s)
        with self.assertRaises(ValueError):
            replay(self.field, self.events, 1, 0.25)
        with self.assertRaises(ValueError):
            contact(self.raw, np.full((32, 32), 2), [0, 0])
        with self.assertRaises(ValueError):
            contact(self.raw, np.ones((32, 32)), [0, 0], radius=-1)

    def test_split_reflects_and_no_image_keeps_null(self):
        from scene_gesture_motion import split_contact

        y, x = np.indices((32, 32))
        prior = np.exp(-0.5 * (np.hypot(y - 21, x - 7) / 4) ** 2)
        f, axis = split_contact(self.field, prior, [120, 347])
        np.testing.assert_array_equal(axis, 0)
        np.testing.assert_array_equal(f.free, self.field.free)
        prior[21, 12] = 1
        f, axis = split_contact(self.field, prior, [120, 347])
        np.testing.assert_array_equal(axis, [1, 0])
        self.assertTrue(f.free[21, 5])
        self.assertFalse(f.free[21, 9])
        flipped = contact(self.raw, np.ones((32, 32)), [391, 347])
        g, axis = split_contact(flipped, prior[:, ::-1], [391, 347])
        np.testing.assert_array_equal(axis, [-1, 0])
        np.testing.assert_array_equal(g.free, f.free[:, ::-1])

    def test_curve_uses_no_elbow_or_joint_label(self):
        from scene_gesture_motion import arc_probe

        a = np.linspace(0, np.pi / 2, 20)
        s = np.stack([a, 40 + 80 * np.cos(a), 347 + 80 * np.sin(a)], axis=1)
        field, fit = arc_probe(self.field, s)
        np.testing.assert_allclose(fit["center"], [40, 347])
        self.assertAlmostEqual(fit["radius"], 80)
        np.testing.assert_allclose(field.matrix[self.grip], np.eye(2))
        self.assertLess(np.linalg.norm(field.matrix[21, 2]), 0.06)
        self.assertIsNone(arc_probe(self.field, s[:4])[1])
        s[:, 1] = 120
        self.assertIsNone(arc_probe(self.field, s)[1])

    def test_smoothed_release_and_noise_cap(self):
        s = [[t, 10 + 100 * t, 1 - 20 * t] for t in (0, 0.02, 0.11, 0.14, 0.23)]
        np.testing.assert_allclose(
            launch(s, acceleration=False, smooth=True)[0], [100, -20]
        )
        stopped = s + [[0.4, *s[-1][1:]]]
        np.testing.assert_allclose(
            launch(stopped, acceleration=False, smooth=True)[0], 0
        )
        np.testing.assert_allclose(
            launch([[0, 0, 0], [0.1, -10, 0], [0.2, -9, 0]])[0], [15, 0]
        )
        with self.assertRaises(ValueError):
            launch(s, smooth=True)
        for smooth in (True, False):
            for accel in (False, True):
                if smooth and accel:
                    continue
                grid = replay(
                    self.field, self.events, 1, 0.2, acceleration=accel, smooth=smooth
                )
                cut = replay(
                    self.field,
                    self.events[:3],
                    1,
                    0.2,
                    acceleration=accel,
                    smooth=smooth,
                )
                np.testing.assert_array_equal(
                    grid[self.field.free], cut[self.field.free]
                )


class RealGestureTest(unittest.TestCase):
    def setUp(self):
        from scene_gesture_probe import MANIFEST, TRACKS, cases, read

        self.data, self.tracks = read(MANIFEST), read(TRACKS)
        self.cases = {c["id"]: c for c in cases(self.data)}

    def test_wrist_only_and_exact_anchors(self):
        from scene_gesture_probe import check_tracks, gesture, reversed_timing

        check_tracks(self.data, self.tracks)
        for key, c in self.cases.items():
            s, event, state = gesture(c, self.tracks)
            self.assertEqual(s.shape[1], 3)
            np.testing.assert_array_equal(s[0, 1:], c["grip"])
            np.testing.assert_array_equal(s[-1, 1:] - s[0, 1:], c["drag"])
            self.assertEqual(event is not None, key in ("early", "flight", "late"))
            self.assertEqual(state == "untimed", key in ("atlas", "lift"))
            if event is not None:
                self.assertEqual(np.count_nonzero(s[:, 0] <= event), 5)
                r = reversed_timing(s, event)
                np.testing.assert_array_equal(r[0], s[0])
                np.testing.assert_array_equal(r[4:], s[4:])
                self.assertFalse(np.array_equal(r, s))
                np.testing.assert_array_equal(
                    gesture(dict(c, points=[]), self.tracks)[0], s
                )
        self.tracks["skip"]["source_sha256"] = "wrong"
        with self.assertRaises(ValueError):
            check_tracks(self.data, self.tracks)

    def test_no_accidental_lift_clock_or_future_wrist(self):
        from scene_gesture_probe import gesture, jitter

        c = self.cases["late"]
        s, event, _ = gesture(c, self.tracks)
        f = contact(np.zeros((5, 2, 32, 32)), np.ones((32, 32)), c["grip"])
        summary = jitter(c, s, f, event, 8)
        self.assertEqual(summary["variants"], 3**8)
        for key in ("early", "flight"):
            a, t, _ = gesture(self.cases[key], self.tracks)
            np.testing.assert_array_equal(s[s[:, 0] <= event], a[a[:, 0] <= t])
        groups = {
            p["name"]: np.array(p["xy"]) // 16 for p in self.cases["atlas"]["points"]
        }
        np.testing.assert_array_equal(groups["Stone"], groups["Knee"])
        self.tracks["skip"]["samples"] = [
            a for a in self.tracks["skip"]["samples"] if a[0] != 29
        ]
        from scene_gesture_probe import check_tracks

        with self.assertRaises(ValueError):
            check_tracks(self.data, self.tracks)
