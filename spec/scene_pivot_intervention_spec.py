"""Falsifiers for a common finite-motion basis and a paired grip intervention."""

import unittest

import numpy as np

from scene_pivot_intervention import contrast, counts, shared_delta
from scene_response_inputs import gesture_window
from scene_response_pivot import center_mask, pair


class PivotInterventionSpec(unittest.TestCase):
    def setUp(self):
        self.mask = np.array([[True, False]])
        self.a = np.array([[[1.0, 0.0], [0.0, 1e6]]])
        self.b = np.array([[[0.0, 1.0], [1e6, 0.0]]])
        self.bank = {"near": self.a, "far": self.b}

    def test_requires_both_signs_even_if_ordered(self):
        summary = counts([[1, -1], [-1, 1], [2, 1], [-1, -2], [0, 0]])
        self.assertEqual(
            summary, dict(paired=1, reverse=1, hits=4, prefer_near=4, ties=2, ordered=3)
        )
        with self.assertRaises(ValueError):
            counts([[np.nan, 1]])

    def test_common_template_and_orientation(self):
        # Very large background, response and template amplitudes must not vote.
        responses = [self.a * 2, self.b * 0.01]
        self.assertEqual(contrast(responses, self.bank, self.mask), [1, -1])
        self.assertEqual(contrast(responses[::-1], self.bank, self.mask), [-1, 1])
        fixed = contrast([self.a, self.a * 100], self.bank, self.mask)
        self.assertEqual(counts([fixed])["paired"], 0)
        with self.assertRaises(ValueError):
            contrast(responses, {"near": self.a, "far": self.a * 2}, self.mask)
        with self.assertRaises(ValueError):
            contrast([self.a, self.b * 0], self.bank, self.mask)

    def test_paired_norm_locality_and_leak_rejection(self):
        _, point, drag, center = pair(16)
        rng = np.random.default_rng(0)
        for shape in [(32, 32, 64), (64, 64, 32)]:
            mask = center_mask(
                shape, center, drag, np.linalg.norm(point - center) / 138
            )
            direction = rng.normal(size=shape)
            old = [direction * 0.1, direction * 0.5]
            delta = shared_delta(direction, old, point, mask)
            self.assertEqual(delta.dtype, np.float32)
            np.testing.assert_allclose(
                np.linalg.norm(delta), np.linalg.norm(direction) * 0.3, rtol=1e-6
            )
            self.assertFalse(delta[mask].any())
            contact = gesture_window(shape, point) > 0
            self.assertFalse(delta[~contact].any())
            np.testing.assert_array_equal(
                delta, shared_delta(direction, old[::-1], point, mask)
            )
            with self.assertRaises(ValueError):
                shared_delta(direction, old, point, contact)
            with self.assertRaises(ValueError):
                shared_delta(direction * 0, old, point, mask)
