"""CPU-only checks for PixelUMM continuation geometry and admission."""

from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import hy_box_i2v_decode as decode


class DecodeInputTest(unittest.TestCase):
    def test_input_contract(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "sample.npy"
            z = np.zeros(decode.SHAPE, dtype=np.float32)
            np.save(path, z)
            np.testing.assert_array_equal(decode.read_latents(path), z)
            for bad in (z.astype(np.float16), z[:10], np.full_like(z, np.nan)):
                np.save(path, bad)
                with self.assertRaises(ValueError):
                    decode.read_latents(path)

    def test_join_keeps_reference_tail_and_full_sample(self):
        reference = np.broadcast_to(
            np.arange(30, dtype=np.float32)[:, None, None, None], decode.SHAPE
        )
        sample = reference + 100
        joined = decode.join(reference, sample)
        self.assertEqual(joined.shape, (35, 9, 16, 32))
        np.testing.assert_array_equal(joined[:5], reference[-5:])
        np.testing.assert_array_equal(joined[5:], sample)
        with self.assertRaises(ValueError):
            decode.join(reference[:5], sample)

    def test_windows_cover_crop_with_twenty_frame_overlap(self):
        self.assertEqual(decode.STARTS, (0, 5, 10, 15, 20, 25))
        coverage = np.zeros(140, dtype=int)
        for start in decode.STARTS:
            coverage[start * 4 : (start + 10) * 4] += 1
        self.assertTrue((coverage > 0).all())
        self.assertEqual(len(coverage[20:140]), 120)
        self.assertTrue((coverage[20:40] == 2).all())


if __name__ == "__main__":
    unittest.main()
