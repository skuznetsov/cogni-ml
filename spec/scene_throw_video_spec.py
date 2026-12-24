import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from scene_throw_video_check import flight, orange


class VideoCheck(unittest.TestCase):
    def test_reference_is_relative_to_release(self):
        f = flight()
        self.assertEqual(f["frame_offsets_at_24fps"], [18, 41])
        t = f["impact_s"]
        self.assertAlmostEqual(1.5 + 7.5 * t - 4.905 * t**2, 0)
        self.assertAlmostEqual(f["range_m"], 6 * t)

    def test_orange_is_only_a_colour_screen(self):
        bgr = np.zeros((12, 15, 3), np.uint8)
        bgr[:5, :5] = [250, 120, 5]  # Avoid uint8 wrap in signed differences.
        bgr[2:4, 8:10] = [21, 40, 140]
        self.assertEqual(orange(bgr), [])
        bgr[4, 10:12] = [21, 40, 140]  # Diagonal connection, six pixels.
        hits = orange(bgr)
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0]["area"], 6)
        self.assertEqual(hits[0]["xywh"], [8, 2, 4, 3])
        bgr[4, 10:12] = [22, 40, 140]
        self.assertEqual(orange(bgr), [])
