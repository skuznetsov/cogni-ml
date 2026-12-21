import unittest
import numpy as np
from hy_pivot_inputs import bars, path_gap


class BarSpec(unittest.TestCase):
    def test_paired_single_frame(self):
        data = list(bars())
        self.assertEqual(len(data), 40)
        for a, b in zip(data[::2], data[1::2]):
            self.assertEqual(a["pair"], b["pair"])
            self.assertEqual((a["answer"], b["answer"]), (0, 1))
            self.assertEqual(a["points"], b["points"])
            self.assertEqual(a["grab"], b["grab"])
            for case in (a, b):
                frames = case["frames"]
                self.assertTrue(np.all(frames[:4] == frames[-1]))
                self.assertFalse(np.array_equal(frames[5], frames[0]))
                self.assertEqual(frames.shape, (8, 256, 256, 3))
                if a["group"] == "bar":
                    values = path_gap(frames[0], case["points"], case["feet"])
                    self.assertLess(values[case["answer"]], values[1 - case["answer"]])
            self.assertEqual(
                np.array_equal(a["frames"][0], b["frames"][0]), a["group"] == "hidden"
            )
            self.assertFalse(np.array_equal(a["frames"][5], b["frames"][5]))
