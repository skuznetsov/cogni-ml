"""Independent CPU tests for the Q4_K signed residual table."""
import struct
import unittest

import numpy as np

import lut8_res4 as codec


def fixture(rows=3, blocks=2):
    rng = np.random.default_rng(418)
    raw = bytearray()
    for i in range(rows * blocks):
        block = bytearray(rng.integers(0, 256, 144, dtype="u1").tobytes())
        struct.pack_into("<ee", block, 0, (0.015625, -0.03125, 0.0)[i % 3], 0.0625)
        raw.extend(block)
    return bytes(raw), (rows, blocks * 256)


def scalar_decode(raw, blob, shape):
    table = np.array(struct.unpack_from("<112e", blob), dtype="f4").reshape(7, 16)
    result = np.empty(shape, dtype="f4")
    flat = result.reshape(-1, 256)
    f = np.float32
    for block_i in range(len(flat)):
        b = raw[block_i*144:(block_i+1)*144]
        d, dm = map(f, struct.unpack_from("<ee", b))
        s = b[4:16]
        for j in range(256):
            g = j // 32
            if g < 4:
                sc, mn = s[g] & 63, s[g+4] & 63
            else:
                sc = (s[g+4] & 15) | ((s[g-4] >> 6) << 4)
                mn = (s[g+4] >> 4) | ((s[g] >> 6) << 4)
            q = (b[16+(j//64)*32+j%32] >> (4*((j//32)%2))) & 15
            scale = f(d*f(sc))
            value = f(f(scale*f(q))-f(dm*f(mn)))
            group, lane = divmod(j, 16)
            nib = block_i*16+group
            code = (blob[224+nib//2] >> (4*(nib % 2))) & 15
            if code:
                k = (code-1) % 7
                sign = f(1 if code <= 7 else -1)
                value = f(value + f(f(scale*table[k, lane])*sign))
            flat[block_i, j] = value
    return result


class ResidualCodecTests(unittest.TestCase):
    def test_independent_layout_all_selectors(self):
        raw, shape = fixture()
        table = (np.arange(112, dtype="f4").reshape(7, 16)-53)/32
        ids = np.arange(np.prod(shape)//16, dtype="u1") % 15
        blob = table.astype("<f2").tobytes() + (ids[::2] | (ids[1::2] << 4)).tobytes()
        got = codec.decode(raw, blob, shape)
        self.assertEqual(got.dtype, np.float32)
        np.testing.assert_array_equal(got.view("u4"), scalar_decode(raw, blob, shape).view("u4"))

    def test_weighted_training_and_determinism(self):
        raw, shape = fixture(rows=5, blocks=2)
        count = int(np.prod(shape))
        identity = bytes(224 + count//32)
        native = scalar_decode(raw, identity, shape)
        rng = np.random.default_rng(3)
        bf = (native + rng.normal(0, .1, shape)).astype("f4")
        energy = np.geomspace(.01, 100, shape[1]).astype("f8")
        bf_before, energy_before = bf.copy(), energy.copy()
        a = codec.fit(raw, bf, energy, 17)
        self.assertEqual(a, codec.fit(raw, bf, energy, 17))
        np.testing.assert_array_equal(bf, bf_before)
        np.testing.assert_array_equal(energy, energy_before)
        self.assertEqual(len(a), 224 + count//32)
        got = codec.decode(raw, a, shape)
        np.testing.assert_array_equal(got, scalar_decode(raw, a, shape))
        initial_error = np.sum((native.astype("f8")-bf)**2 * energy)
        final_error = np.sum((got.astype("f8")-bf)**2 * energy)
        self.assertLess(final_error, initial_error)
        initial_group = (((native.astype("f8")-bf)**2) * energy).reshape(-1, 16).sum(axis=1)
        final_group = (((got.astype("f8")-bf)**2) * energy).reshape(-1, 16).sum(axis=1)
        self.assertTrue(np.all(final_group <= initial_group + 1e-13))

    def test_zero_energy_and_zero_scale_keep_native(self):
        raw, shape = fixture()
        identity = bytes(224 + np.prod(shape)//32)
        native = scalar_decode(raw, identity, shape)
        blob = codec.fit(raw, native + np.float32(1), np.zeros(shape[1]), 7)
        self.assertEqual(blob[224:], bytes(len(blob)-224))
        np.testing.assert_array_equal(codec.decode(raw, blob, shape), native)
        blob = codec.fit(raw, native, np.ones(shape[1]), 7)
        self.assertEqual(blob[224:], bytes(len(blob)-224))

    def test_invalid_inputs(self):
        raw, shape = fixture(rows=1, blocks=1)
        blob = bytes(224 + np.prod(shape)//32)
        for badshape in ((1, 255), (0, 256), (256,), (1, 512)):
            with self.assertRaises(ValueError):
                codec.decode(raw, blob, badshape)
        for bad in (blob[:-1], blob+b"\0", blob[:224]+bytes([15])+blob[225:],
                    blob[:224]+bytes([240])+blob[225:]):
            with self.assertRaises(ValueError):
                codec.decode(raw, bad, shape)
        bad = bytearray(blob)
        struct.pack_into("<e", bad, 0, float("nan"))
        with self.assertRaises(ValueError):
            codec.decode(raw, bytes(bad), shape)
        badraw = bytearray(raw)
        struct.pack_into("<e", badraw, 0, float("inf"))
        with self.assertRaises(ValueError):
            codec.decode(bytes(badraw), blob, shape)
        bf = np.zeros(shape, dtype="f4")
        for energy in (np.ones(shape), np.ones(shape[1]-1), -np.ones(shape[1]),
                       np.full(shape[1], np.nan)):
            with self.assertRaises(ValueError):
                codec.fit(raw, bf, energy, 1)
        with self.assertRaises(ValueError):
            codec.fit(raw, np.full(shape, np.inf, dtype="f4"), np.ones(shape[1]), 1)
        with self.assertRaises(ValueError):
            codec.fit(raw[:-1], bf, np.ones(shape[1]), 1)


if __name__ == "__main__":
    unittest.main()
