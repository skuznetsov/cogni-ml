"""Independent CPU tests for the fixed-header GGUF down codec."""
import struct
import unittest

import numpy as np

import lut8_down as codec


def scalar_decode(raw, kind):
    """Decode directly from GGUF's byte layout, one value at a time."""
    size = {"Q4_K": 144, "Q6_K": 210}[kind]
    result = []
    f = np.float32
    for off in range(0, len(raw), size):
        b = raw[off:off+size]
        if kind == "Q4_K":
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
                result.append(f(f(f(d*f(sc))*f(q))-f(dm*f(mn))))
        else:
            d = f(struct.unpack_from("<e", b, 208)[0])
            for j in range(256):
                half, lane = divmod(j, 128)
                group, i = divmod(lane, 32)
                lo = b[half*64 + i + (32 if group in (1, 3) else 0)]
                lo = (lo >> (4 if group >= 2 else 0)) & 15
                hi = (b[128+half*32+i] >> (2*group)) & 3
                sc = struct.unpack_from("b", b, 192+j//16)[0]
                result.append(f(f(d*f(sc))*f((lo | (hi << 4))-32)))
    return np.array(result, dtype="f4")


def fixtures(kind, n=5):
    rng = np.random.default_rng(920)
    size = {"Q4_K": 144, "Q6_K": 210}[kind]
    blocks = []
    for i in range(n):
        b = bytearray(rng.integers(0, 256, size, dtype="u1").tobytes())
        if kind == "Q4_K":
            struct.pack_into("<ee", b, 0, [0.03125, -0.015625, 0, 0.25, 0.00006103515625][i % 5],
                             [0.0625, 0.125, 0.125, 0, -0.0625][i % 5])
        else:
            struct.pack_into("<e", b, 208, [0.03125, -0.015625, 0, 0.25, 0.00006103515625][i % 5])
        blocks.append(b)
    return b"".join(blocks)


class DownCodecTests(unittest.TestCase):
    def test_scalar_decode_and_identity(self):
        for kind in ("Q4_K", "Q6_K"):
            raw = fixtures(kind)
            expected = scalar_decode(raw, kind).reshape(1, -1)
            decoded = codec.decode(raw, kind, expected.shape)
            self.assertEqual(decoded.dtype, np.float32)
            np.testing.assert_array_equal(decoded.view("u4"), expected.view("u4"))
            self.assertEqual(codec.project(raw, kind, decoded), raw)

    def test_projection_is_nearest_legal_and_preserves_headers(self):
        rng = np.random.default_rng(41)
        for kind in ("Q4_K", "Q6_K"):
            raw = fixtures(kind)
            old = codec.decode(raw, kind, (5, 256))
            target = (old + rng.normal(0, .6, old.shape)).astype("f4")
            packed = codec.project(raw, kind, target)
            new = scalar_decode(packed, kind).reshape(5, 256)
            size = {"Q4_K": 144, "Q6_K": 210}[kind]
            for i in range(5):
                a, b = raw[i*size:(i+1)*size], packed[i*size:(i+1)*size]
                if kind == "Q4_K":
                    self.assertEqual(a[:16], b[:16])
                else:
                    self.assertEqual(a[192:], b[192:])
            # Enumerate every legal code by filling the code bits uniformly.
            options = []
            for q in range(16 if kind == "Q4_K" else 64):
                blocks = []
                for i in range(5):
                    b = bytearray(raw[i*size:(i+1)*size])
                    if kind == "Q4_K":
                        b[16:] = bytes([q | (q << 4)])*128
                    else:
                        b[:128] = bytes([(q & 15) | ((q & 15) << 4)])*128
                        b[128:192] = bytes([(q >> 4)*85])*64
                    blocks.append(b)
                options.append(scalar_decode(b"".join(blocks), kind).reshape(5, 256))
            best = np.min(np.abs(np.stack(options).astype("f8")-target), axis=0)
            np.testing.assert_array_equal(np.abs(new.astype("f8")-target), best)
            # Zero header scale makes every code equivalent. Keep every original bit.
            z = 2*size
            self.assertEqual(raw[z:z+size], packed[z:z+size])

    def test_ties_keep_original_code(self):
        for kind in ("Q4_K", "Q6_K"):
            raw = fixtures(kind, 1)
            original = codec.decode(raw, kind, (1, 256))
            # A target equal to a decoded code must preserve all original bytes.
            self.assertEqual(codec.project(raw, kind, original), raw)

        # Both codes 0 and 1 are equally distant from the target. Start on
        # code 1 to catch an implementation that always rounds to code 0.
        q4 = bytearray(144)
        struct.pack_into("<ee", q4, 0, .25, 0)
        q4[4:8] = bytes([1])*4
        q4[12:16] = bytes([1])*4
        q4[16:] = bytes([0x11])*128
        q6 = bytearray(210)
        q6[:128] = bytes([0x11])*128
        q6[128:192] = bytes([0xaa])*64
        q6[192:208] = bytes([1])*16
        struct.pack_into("<e", q6, 208, .25)
        for kind, raw in (("Q4_K", bytes(q4)), ("Q6_K", bytes(q6))):
            target = np.full((1, 256), .125, dtype="f4")
            np.testing.assert_array_equal(codec.decode(raw, kind, target.shape),
                                          np.full_like(target, .25))
            self.assertEqual(codec.project(raw, kind, target), raw)

    def test_invalid_inputs(self):
        for kind in ("Q4_K", "Q6_K"):
            raw = fixtures(kind, 1)
            for shape in ((1, 255), (0, 256), (256,), (2, 256)):
                with self.assertRaises(ValueError):
                    codec.decode(raw, kind, shape)
            with self.assertRaises(ValueError):
                codec.decode(raw[:-1], kind, (1, 256))
            with self.assertRaises(ValueError):
                codec.project(raw, kind, np.full((1, 256), np.nan, dtype="f4"))
            bad = bytearray(raw)
            struct.pack_into("<e", bad, 0 if kind == "Q4_K" else 208, float("nan"))
            with self.assertRaises(ValueError):
                codec.decode(bytes(bad), kind, (1, 256))
            with self.assertRaises(ValueError):
                codec.project(bytes(bad), kind, np.zeros((1, 256), dtype="f4"))
        with self.assertRaises(ValueError):
            codec.decode(b"", "Q5_K", (1, 256))


if __name__ == "__main__":
    unittest.main()
