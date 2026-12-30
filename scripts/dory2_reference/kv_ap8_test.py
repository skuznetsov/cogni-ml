import unittest

import numpy as np

from kv_ap8 import block_gain, block_mask, decode, encode, reconstruct
from kv_residual import attention


class AdaptiveP8Tests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(121)
        self.values = rng.standard_normal((128, 2, 8, 128)).astype('<f2')
        self.values[0, 0, 0, 0] = -0.
        self.fits = {}
        n = self.values.size // 128
        for count in (2, 4):
            codes = rng.integers(0, 256, (n, 128), dtype='u1')
            moments = rng.uniform(.01, 2, (n, 2)).astype('<f2')
            indices = np.tile(np.array([0, 127] if count == 2 else [0, 1, 126, 127], 'u1'), (n, 1))
            self.fits[count] = codes, moments, indices

    def test_block_boundaries_and_byte_contract(self):
        v = self.values
        for fraction in (0, 50, 100):
            wide = block_mask(np.arange(32).reshape(8, 2, 2), fraction)
            self.assertEqual(wide.sum(), 32*fraction//100)
            blob = encode(v, self.fits, wide)
            self.assertEqual(len(blob), v.size + 32*4 + 64*(32*8+4*wide.sum()))
            got = decode(blob, len(v))
            choices = [reconstruct(v, self.fits[n]) for n in (2, 4)]
            expected = np.where(wide.transpose(1, 2, 0).repeat(64, axis=0)[..., None], choices[1], choices[0])
            self.assertEqual(got.tobytes(), expected.tobytes())
            self.assertEqual(got[..., [0, 127]].tobytes(), v[..., [0, 127]].tobytes())
            self.assertEqual(blob, encode(np.asfortranarray(v), self.fits, wide))
            self.assertEqual(blob[0], 0)
            self.assertEqual(blob[2], self.fits[4 if wide[0,0,0] else 2][0][0,2])

    def test_rejects_stale_or_noncanonical_data(self):
        v = self.values
        blob = encode(v, self.fits, np.ones((8, 2, 2), dtype=bool))
        offset = v.size + 32*4
        for i, value in [(v.size, 0), (offset+4, 1), (offset+8, 0), (offset+9, 128),
                         (offset+3, 255), (offset+1, 127), (offset+6, 127)]:
            bad = bytearray(blob)
            bad[i] = value
            with self.assertRaises(ValueError, msg=(i, value)):
                decode(bytes(bad), len(v))
        for bad in (blob[:-1], blob+b'1', b''):
            with self.assertRaises(ValueError):
                decode(bad, len(v))
        with self.assertRaises(ValueError):
            decode(blob, 127)

    def test_gain_matches_isolated_attention_derivative(self):
        kv = self.values[:66].astype('d')
        rng = np.random.default_rng(121)
        q = rng.standard_normal((2, 24, 128))
        cold = kv[:64]
        for side in (0, 1):
            delta = np.zeros_like(kv)
            delta[63, side, 7] = rng.standard_normal(128)
            gain = block_gain(q, kv, cold + delta[:64], cold)
            step = 1e-4
            derivative = (attention(q, kv + step*delta) - attention(q, kv - step*delta))/(2*step)
            self.assertAlmostEqual(gain[7, 0, side], float((derivative**2).sum()), places=8)
            self.assertEqual(np.count_nonzero(gain), 1)
        with self.assertRaises(ValueError):
            block_gain(q, kv[:65], cold, cold)

    def test_gain_ignores_cancellation_but_attention_preserves_it(self):
        # Equal probabilities make opposite V perturbations cancel exactly.
        kv = np.zeros((65, 2, 8, 128))
        q = np.zeros((1, 24, 128))
        altered = kv.copy()
        altered[:2, 1, 0, 0] = [1., -1.]
        gain = block_gain(q, kv, altered[:64], kv[:64])
        self.assertGreater(gain[0, 0, 1], 0)
        np.testing.assert_array_equal(attention(q, altered), attention(q, kv))

    def test_selection_is_stable_and_rejects_invalid_scores(self):
        for score in (np.array([np.nan]), np.array([np.inf])):
            with self.assertRaises(ValueError):
                block_mask(score, 50)
        np.testing.assert_array_equal(block_mask(np.array([2., 2., 3., -1.]), 50),
                                      [True, False, True, False])
        for percent in (-1, 101):
            with self.assertRaises(ValueError):
                block_mask(np.ones(10), percent)


if __name__ == '__main__':
    unittest.main()
