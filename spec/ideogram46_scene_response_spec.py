import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from ideogram46_scene_response import pack, unpack


class IdeogramPackingTest(unittest.TestCase):
    def test_native_patch_order(self):
        packed = np.arange(32 * 32 * 128, dtype=np.float32)
        image = unpack(packed)
        self.assertEqual(image.shape, (64, 64, 32))
        np.testing.assert_array_equal(
            image[3, 5], packed.reshape(32, 32, 128)[1, 2, 96:128]
        )
        np.testing.assert_array_equal(pack(image), packed)

    def test_spatial_round_trip(self):
        image = np.arange(64 * 64 * 32, dtype=np.float32).reshape(64, 64, 32)
        np.testing.assert_array_equal(unpack(pack(image)), image)


if __name__ == "__main__":
    unittest.main()
