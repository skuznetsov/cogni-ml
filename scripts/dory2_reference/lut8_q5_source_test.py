import os
import struct
import unittest

import numpy as np

from lut8_q4_source import Q5Source


def scalar_q5(raw):
    """Decode one GGML Q5_K block using the documented field layout."""
    if len(raw) != 176:
        raise ValueError("one block required")
    d, dmin = struct.unpack_from("<ee", raw)
    d, dmin = np.float32(d), np.float32(dmin)
    scales = raw[4:16]
    high = raw[16:48]
    low = raw[48:176]
    out = []
    for group in range(8):
        if group < 4:
            scale = scales[group] & 63
            minimum = scales[group + 4] & 63
        else:
            scale = (scales[group + 4] & 15) | ((scales[group - 4] >> 6) << 4)
            minimum = (scales[group + 4] >> 4) | ((scales[group] >> 6) << 4)
        scale = np.float32(d * np.float32(scale))
        minimum = np.float32(dmin * np.float32(minimum))
        for j in range(32):
            code = (low[(group // 2) * 32 + j] >> (4 * (group % 2))) & 15
            code |= ((high[j] >> group) & 1) << 4
            out.append(np.float32(np.float32(code) * scale - minimum))
    return np.array(out, dtype=np.float32)


@unittest.skipUnless(os.environ.get("GGML_BASE_LIBRARY"), "set GGML_BASE_LIBRARY to run GGML checks")
class Q5SourceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = Q5Source(os.environ["GGML_BASE_LIBRARY"])

    def test_ggml_interop_and_independent_scalar(self):
        rng = np.random.default_rng(51)
        x = rng.standard_normal((3, 512), dtype=np.float32) * np.float32(0.07)
        raw = self.source.encode(x)
        self.assertEqual(len(raw), 3 * 2 * 176)
        expected = np.stack([scalar_q5(raw[i:i+176]) for i in range(0, len(raw), 176)])
        np.testing.assert_array_equal(self.source.decode(raw, x.shape), expected.reshape(x.shape))
        self.assertLess(np.linalg.norm(expected.reshape(x.shape) - x) / np.linalg.norm(x), 0.10)
        self.assertEqual(self.source.encode(x[:, ::-1]), self.source.encode(x[:, ::-1].copy()))

    def test_independent_arbitrary_packed_blocks(self):
        rng = np.random.default_rng(820)
        for _ in range(12):
            raw = bytearray(rng.bytes(176))
            raw[:4] = struct.pack("<ee", 0.03125, 0.0625)
            raw = bytes(raw)
            np.testing.assert_array_equal(self.source.decode(raw, (1, 256))[0], scalar_q5(raw))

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
        for raw, shape in ((bytes(175), (1, 256)), (bytes(176), (1, 255)),
                           (bytearray(176), (1, 256)), (bytes(176), (1,)),
                           (bytes(176), (1, 256.0))):
            with self.subTest(shape=shape):
                with self.assertRaises(ValueError):
                    self.source.decode(raw, shape)


if __name__ == "__main__":
    unittest.main()
