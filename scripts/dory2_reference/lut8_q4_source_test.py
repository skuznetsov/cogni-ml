import os
import unittest

import numpy as np

from lut8_q4_source import Q4Source
from lut8_down import decode


@unittest.skipUnless(os.environ.get("GGML_BASE_LIBRARY"), "set GGML_BASE_LIBRARY to run GGML checks")
class Q4SourceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = Q4Source(os.environ["GGML_BASE_LIBRARY"])

    def test_round_trip_matches_independent_decoder(self):
        rng = np.random.default_rng(31)
        x = rng.standard_normal((3, 512), dtype=np.float32) * np.float32(0.07)
        raw = self.source.encode(x)
        self.assertEqual(len(raw), 3 * 2 * 144)
        actual = self.source.decode(raw, x.shape)
        expected = decode(raw, "Q4_K", x.shape)
        np.testing.assert_array_equal(actual, expected)
        self.assertLess(np.linalg.norm(actual - x) / np.linalg.norm(x), 0.15)
        reversed_x = x[:, ::-1]
        self.assertFalse(reversed_x.flags.c_contiguous)
        self.assertEqual(self.source.encode(reversed_x),
                         self.source.encode(reversed_x.copy()))

    def test_rejects_invalid_inputs(self):
        for x in (np.zeros((1, 256), dtype=np.float64),
                  np.zeros((256,), dtype=np.float32),
                  np.zeros((1, 255), dtype=np.float32),
                  np.zeros((0, 256), dtype=np.float32),
                  np.full((1, 256), np.nan, dtype=np.float32),
                  np.full((1, 256), np.inf, dtype=np.float32),
                  np.full((1, 256), 1e30, dtype=np.float32)):
            with self.subTest(shape=x.shape, dtype=x.dtype):
                with self.assertRaises(ValueError):
                    self.source.encode(x)
        with self.assertRaises(ValueError):
            self.source.decode(bytes(143), (1, 256))
        with self.assertRaises(ValueError):
            self.source.decode(bytes(144), (1, 255))


if __name__ == "__main__":
    unittest.main()
