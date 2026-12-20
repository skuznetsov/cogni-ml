import unittest

import numpy as np
from qwen_image21_scene_wrist_trace import sign_flip, silhouette, transfer


class WristTraceSpec(unittest.TestCase):
    def test_projection_is_signed_and_not_a_distance(self):
        a, b = np.array([1, 0]), np.array([3, 0])
        self.assertEqual(transfer(a, b, b), dict(projection=1, distance_ratio=0))
        off_axis = transfer(a, b, np.array([2, 2]))
        self.assertEqual(off_axis["projection"], 0.5)
        self.assertGreater(off_axis["distance_ratio"], 1)
        self.assertLess(transfer(a, b, -b)["projection"], 0)
        with self.assertRaises(ValueError):
            transfer(a, a, b)

    def test_sign_flip_has_an_exact_control_and_rejects_collapsed_axis(self):
        a, b = np.array([1.0, 2.0]), np.array([1.0, 0.0])
        self.assertEqual(sign_flip(a, b, 2 * b - a)["up_error_vs_hold"], 0)
        self.assertGreater(sign_flip(a, b, a)["down_error_vs_hold"], 1)
        with self.assertRaises(ValueError):
            sign_flip(a, b, b)

    def test_missing_silhouette_is_not_a_zero_coordinate(self):
        target = np.full((256, 256, 3), 255, np.uint8)
        self.assertIsNone(silhouette(target)["90"])
        target[80:101, 170:200] = 20
        target[10, 10] = 0
        self.assertEqual(silhouette(target)["90"], 90)
