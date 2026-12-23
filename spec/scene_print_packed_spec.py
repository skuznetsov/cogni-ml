"""CPU checks for the packed-latent print readout."""

import unittest

import numpy as np

import scene_print_packed as probe


def fixture(channels, seed):
    rng = np.random.default_rng(seed)
    if channels == 64:
        z = rng.normal(size=(32, 32, 64)).astype(np.float32)
        # Four distinct spatial quadrants per Qwen token.
        bits = z[:, :, :4].reshape(32, 32, 2, 2) > 0
        printed = np.repeat(np.repeat(bits.transpose(0, 2, 1, 3).reshape(64, 64), 8, 0), 8, 1)
        z = z.reshape(1024, 64)
    else:
        # Construct packed tokens directly in row-major subcell order.
        z = rng.normal(size=(32, 32, 2, 2, 32)).astype(np.float32)
        bits = z[:, :, :, :, 0] > 0
        printed = np.repeat(np.repeat(bits.transpose(0, 2, 1, 3).reshape(64, 64), 8, 0), 8, 1)
        z = z.reshape(1024, 128)
    dress = np.zeros((512, 512), dtype=bool)
    dress[32:480, 64:448] = True
    return z, dress, printed & dress


class PackedPrintSpec(unittest.TestCase):
    def test_spatial_order_and_wrong_pairing(self):
        for channels in (64, 128):
            with self.subTest(channels=channels):
                train = [fixture(channels, i) for i in range(3)]
                model = probe.fit(iter(train))
                z, dress, printed = fixture(channels, 91)
                score = probe.predict(model, z, dress)
                self.assertEqual(score.shape, (512, 512))
                self.assertEqual(score.dtype, np.float32)
                self.assertTrue(np.isfinite(score).all())
                self.assertTrue(np.all(score[~dress] == 0))
                self.assertGreater(np.mean((score[dress] >= 0.5) == printed[dress]), 0.80)
                wrong = probe.predict(model, train[0][0], dress)
                self.assertLess(np.mean((wrong[dress] >= 0.5) == printed[dress]), 0.60)

    def test_ideogram_unpack_order(self):
        z = np.arange(1024 * 128, dtype=np.float32).reshape(1024, 128)
        grid = probe._grid(z)
        for y, x in ((0, 0), (1, 0), (0, 1), (9, 14), (63, 63)):
            token = (y // 2) * 32 + x // 2
            offset = ((y % 2) * 2 + x % 2) * 32
            np.testing.assert_array_equal(grid[y, x], z[token, offset : offset + 32])

    def test_validation(self):
        z, dress, printed = fixture(64, 0)
        with self.assertRaises(ValueError):
            probe.fit([])
        with self.assertRaises(ValueError):
            probe.fit([(z, dress, printed), fixture(128, 0)])
        with self.assertRaises(ValueError):
            probe.fit([(z, dress, ~dress)])
        with self.assertRaises(ValueError):
            probe.predict(probe.fit([(z, dress, printed)]), z[:, :32], dress)


if __name__ == "__main__":
    unittest.main()
