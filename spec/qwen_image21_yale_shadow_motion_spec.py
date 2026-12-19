#!/usr/bin/env python3
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import qwen_image21_yale_shadow_motion as motion


def shadow(x):
    _, xx = np.mgrid[0:192, 0:192]
    return .7 - .35 * np.exp(-((xx - x) / 5) ** 2)


class ShadowMotionSpec(unittest.TestCase):
    def test_switched_shadow_beats_old_and_flat(self):
        source, target = shadow(85), shadow(107)
        correct = motion.measure(source, target, target)
        old = motion.measure(source, target, source)
        flat = motion.measure(source, target, np.full((192, 192), .7))
        dim = motion.measure(source, target, .7 + .02 * (target - .7))
        self.assertTrue(correct["eligible"])
        self.assertTrue(correct["direction_correct"])
        self.assertLess(correct["placement_error_px"], 1e-8)
        self.assertGreater(old["placement_error_px"], 15)
        self.assertFalse(old["direction_correct"])
        self.assertFalse(flat["candidate_reliable"])
        self.assertFalse(dim["candidate_reliable"])
        self.assertGreater(flat["penalized_placement_error_px"], old["penalized_placement_error_px"])
        self.assertLess(dim["contrast_ratio"], .1)
        self.assertGreater(flat["profile_mae"], correct["profile_mae"])

    def test_distinguish_removing_old_darkness_from_adding_new(self):
        source, target = shadow(85), shadow(107)
        for candidate, amount in [(target, 1), (source, 0)]:
            result = motion.measure(source, target, candidate)
            self.assertAlmostEqual(result["old_darkness_removed"], amount)
            self.assertAlmostEqual(result["new_darkness_added"], amount)
        s = np.array([[-.5, .5, 0.]])
        t = np.array([[0., .5, -.5]])
        both = np.array([[-.5, 1., -.5]])
        self.assertEqual(motion.darkness_transfer(s, t, both), (0., 1.))
        self.assertEqual(motion.darkness_transfer(s, t, np.zeros_like(s)), (1., 0.))
        self.assertEqual(motion.darkness_transfer(s, s, t), (None, None))

    def test_eligibility_is_independent_of_candidate(self):
        source = shadow(85)
        for candidate in (shadow(107), source, np.full((192, 192), .5)):
            self.assertFalse(motion.measure(source, source, candidate)["eligible"])


if __name__ == "__main__":
    unittest.main()
