"""Independent byte-layout and selection checks for the group Gaussian codec."""
import struct
import unittest

import numpy as np

import lut8_g32 as codec


_POS_BITS = (0x3da18fb8, 0x3e747262, 0x3ecf6cea, 0x3f158a3a,
             0x3f491a06, 0x3f8408fb, 0x3fb45dcf, 0x4007469a)
POS = tuple(struct.unpack("<f", struct.pack("<I", n))[0] for n in _POS_BITS)


def block(d=2**-12, dm=0.0, sc=(8,)*8, mn=(0,)*8, q=None):
    """Write a GGML Q4_K block using the published scalar field layout."""
    if q is None:
        q = [[0]*32 for _ in range(8)]
    b = bytearray(144)
    struct.pack_into("<ee", b, 0, d, dm)
    for g in range(4):
        b[4+g] = sc[g] | ((sc[g+4] >> 4) << 6)
        b[8+g] = mn[g] | ((mn[g+4] >> 4) << 6)
        b[12+g] = (sc[g+4] & 15) | ((mn[g+4] & 15) << 4)
    for g in range(8):
        for j in range(32):
            b[16+(g//2)*32+j] |= q[g][j] << (4*(g % 2))
    return bytes(b)


def scalar(b):
    """Decode a single block with scalar bit operations."""
    bits, = struct.unpack_from("<H", b)
    mixed = bool(bits & 0x8000)
    d, = struct.unpack("<e", struct.pack("<H", bits & 0x7fff))
    dm, = struct.unpack_from("<e", b, 2)
    result, selected = [], []
    for g in range(8):
        if g < 4:
            sc, mn = b[4+g] & 63, b[8+g] & 63
        else:
            sc = (b[12+g-4] & 15) | ((b[4+g-4] >> 6) << 4)
            mn = (b[12+g-4] >> 4) | ((b[8+g-4] >> 6) << 4)
        gaussian = mixed and sc < 8
        selected.append(gaussian)
        for j in range(32):
            q = (b[16+(g//2)*32+j] >> (4*(g % 2))) & 15
            if gaussian:
                c = POS[q] if q < 8 else -POS[15-q]
                v = np.float32(np.float32(d * (64*sc+mn)) * np.float32(c))
            else:
                v = np.float32(np.float32(np.float32(d*sc) * q)
                               - np.float32(dm*mn))
            result.append(v)
    return np.array(result, dtype="f4"), selected


class GroupCodecTests(unittest.TestCase):
    def test_mixed_decode_and_native_collision(self):
        q = [[(g*7+j) % 16 for j in range(32)] for g in range(8)]
        native = block(dm=2**-9, sc=(0, 7, 8, 63, 19, 31, 48, 9),
                       mn=(1, 63, 5, 17, 63, 19, 47, 0), q=q)
        mixed = bytearray(block(dm=2**-9, sc=(0, 7, 8, 63, 19, 31, 48, 9),
                                mn=(1, 63, 5, 17, 63, 19, 47, 0), q=q))
        mixed[1] |= 128
        raw = native + bytes(mixed) + block()*10
        expected = [scalar(raw[i:i+144]) for i in range(0, len(raw), 144)]
        np.testing.assert_array_equal(codec.decode(raw).view("u4"),
                                      np.concatenate([v for v, _ in expected]).reshape(1, 3072).view("u4"))
        np.testing.assert_array_equal(codec.mask(raw),
                                      np.array([m for _, m in expected]).reshape(1, 12, 8))
        self.assertFalse(codec.mask(raw)[0, 0].any())
        self.assertEqual(codec.mask(raw)[0, 1].tolist(), [True, True]+[False]*6)

    def test_fit_mixed_groups_and_importance(self):
        b = block()
        raw = b * 12
        w = np.zeros((1, 3072), dtype="f4")
        target = np.array([POS[j % 8] if j % 16 < 8 else -POS[15-j % 16]
                           for j in range(32)], dtype="f4") * np.float32(137 * 2**-12)
        w[0, :32] = target
        w[0, 0] = 0  # The only important value is exactly native.
        w[0, 32:64] = target[::-1]
        importance = np.ones(3072, dtype="f8")
        importance[:32] = 0
        importance[0] = 1
        packed = codec.fit(raw, w, importance)
        self.assertEqual(len(packed), len(raw))
        mask = codec.mask(packed)
        self.assertFalse(mask[0, 0, 0])
        self.assertTrue(mask[0, 0, 1])
        self.assertFalse(mask[0, 0, 2:].any())
        self.assertEqual(packed[144:], raw[144:])
        decoded = codec.decode(packed)
        self.assertLess(np.sum((decoded[0, 32:64] - w[0, 32:64])**2),
                        np.sum(w[0, 32:64]**2))
        # The independent scalar decoder checks both nibbles and the scale tag.
        expected, _ = scalar(packed[:144])
        np.testing.assert_array_equal(decoded[0, :256].view("u4"), expected.view("u4"))

    def test_skip_collision_and_blank_blocks_exactly(self):
        blank = bytes(144)
        collision = block(sc=(8, 8, 7, 8, 8, 8, 8, 8))
        raw = blank + collision + block()*10
        w = np.full((1, 3072), .03, dtype="f4")
        packed = codec.fit(raw, w, np.ones(3072, dtype="f8"))
        self.assertEqual(packed[:288], raw[:288])
        self.assertFalse(codec.mask(packed)[0, :2].any())

    def test_invalid_inputs(self):
        raw = block()*12
        w = np.zeros((1, 3072), dtype="f4")
        imp = np.ones(3072, dtype="f8")
        for bits in (0x8000, 0xbc00, 0x7c00, 0x7e01):
            bad = bytearray(raw)
            struct.pack_into("<H", bad, 0, bits)
            with self.assertRaises(ValueError):
                codec.fit(bytes(bad), w, imp)
        for bits in (0x7c00, 0x7e01, 0xfc00):
            bad = bytearray(raw)
            struct.pack_into("<H", bad, 2, bits)
            with self.assertRaises(ValueError):
                codec.fit(bytes(bad), w, imp)
            with self.assertRaises(ValueError):
                codec.decode(bytes(bad))
        with self.assertRaises(ValueError):
            codec.decode(raw[:-1])
        with self.assertRaises(ValueError):
            codec.fit(raw, w[:, :-1], imp)
        with self.assertRaises(ValueError):
            codec.fit(raw, w, imp[:-1])
        for bad_imp in (np.full(3072, -1., dtype="f8"), np.full(3072, np.nan, dtype="f8")):
            with self.assertRaises(ValueError):
                codec.fit(raw, w, bad_imp)
        for margin in (-.1, 1.1, np.nan):
            with self.assertRaises(ValueError):
                codec.fit(raw, w, imp, margin=margin)

    def test_random_native_and_preserved_fields(self):
        rng = np.random.default_rng(54)
        blocks = []
        for _ in range(12):
            sc = tuple(int(v) for v in rng.integers(8, 64, 8))
            mn = tuple(int(v) for v in rng.integers(0, 64, 8))
            q = rng.integers(0, 16, (8, 32)).tolist()
            blocks.append(block(d=2**-12, dm=-2**-13, sc=sc, mn=mn, q=q))
        raw = b"".join(blocks)
        expected = np.concatenate([scalar(b)[0] for b in blocks]).reshape(1, 3072)
        np.testing.assert_array_equal(codec.decode(raw).view("u4"), expected.view("u4"))
        # A margin of one can never select a group, including zero-loss groups.
        imp = np.ones(3072, dtype="f8")
        w = rng.normal(0, .1, (1, 3072)).astype("f4")
        self.assertEqual(codec.fit(raw, w, imp, margin=1), raw)
        packed = codec.fit(raw, w, imp)
        flags = codec.mask(packed).reshape(12, 8)
        for i, (a, b) in enumerate(zip(blocks, (packed[j:j+144] for j in range(0, len(packed), 144)))):
            self.assertEqual(a[0], b[0])
            self.assertEqual(a[1] & 127, b[1] & 127)
            self.assertEqual(a[2:4], b[2:4])
            # A scalar re-encoding with the selected groups restored checks
            # all original native fields and nibble positions independently.
            for g in np.flatnonzero(~flags[i]):
                if g < 4:
                    self.assertEqual(a[4+g] & 63, b[4+g] & 63)
                    self.assertEqual(a[8+g] & 63, b[8+g] & 63)
                else:
                    self.assertEqual(a[4+g-4] >> 6, b[4+g-4] >> 6)
                    self.assertEqual(a[8+g-4] >> 6, b[8+g-4] >> 6)
                    self.assertEqual(a[12+g-4], b[12+g-4])
                for j in range(32):
                    k, shift = 16+(g//2)*32+j, 4*(g % 2)
                    self.assertEqual((a[k] >> shift) & 15, (b[k] >> shift) & 15)

    def test_reject_noncanonical_tag_and_nonfinite_weights(self):
        tagged = bytearray(block())
        tagged[1] |= 128
        for op in (codec.decode, codec.mask):
            with self.assertRaises(ValueError):
                op(bytes(tagged)*12)
        w = np.zeros((1, 3072), dtype="f4")
        w[0, -1] = np.inf
        with self.assertRaises(ValueError):
            codec.fit(bytes(144)*12, w, np.ones(3072, dtype="f8"))

    def test_malformed_mixed_scale(self):
        b = bytearray(block(sc=(0,)*8))
        b[1] |= 128
        with self.assertRaises(ValueError):
            codec.decode(bytes(b)*12)
        with self.assertRaises(ValueError):
            codec.mask(bytes(b)*12)


if __name__ == "__main__":
    unittest.main()
