"""CPU tests for the mixed P4/P6/P8 Dory2 KV reference codec."""

from __future__ import annotations

import struct
import unittest

import numpy as np

from kv_mix_codec import LUT, _decode_codes, _encode_codes, decode, encode, fit, reconstruct


def _values(rows: int = 32, seed: int = 8031) -> np.ndarray:
    rng = np.random.default_rng(seed)
    values = rng.normal(0.0, 1.35, (rows, 2, 8, 128)).astype(np.float16)
    values[::7, :, :, 13] += np.float16(6.0)
    values[::11, :, :, 117] -= np.float16(4.0)
    return values


class KVMixCodecTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.values = _values()
        cls.fits = fit(cls.values)
        cls.plan = np.array(
            [4, 6, 8, 4, 6, 8, 4, 6, 8, 4, 6, 8, 4, 6, 8, 4], dtype=np.uint8
        ).reshape(8, 1, 2)
        cls.blob = encode(cls.values, cls.fits, cls.plan)

    def test_flat_lut_has_canonical_sections(self):
        self.assertEqual(LUT.dtype.str, "<f4")
        self.assertEqual(LUT.shape, (336,))
        for start, width, positive in ((0, 16, 8), (16, 64, 32), (80, 256, 128)):
            section = LUT[start:start + width]
            np.testing.assert_array_equal(section[positive:], -section[:positive][::-1])
            self.assertTrue(np.all(section[:positive][1:] > section[:positive][:-1]))

    def test_all_three_code_packings_round_trip(self):
        rng = np.random.default_rng(937)
        for bits in (4, 6, 8):
            codes = rng.integers(0, 1 << bits, (3, 32, 128), dtype=np.uint8)
            packed = _encode_codes(codes, bits)
            self.assertEqual(packed.shape[-1], {4: 64, 6: 96, 8: 128}[bits])
            np.testing.assert_array_equal(_decode_codes(packed, bits), codes)

    def test_p6_lane_matches_the_metal_word_and_high_byte(self):
        # A self-consistent encoder/decoder pair could still disagree with
        # the shader about the order of the low nibbles or high bit pairs.
        codes = np.tile(np.array([0x01, 0x12, 0x23, 0x34], dtype=np.uint8), (1, 32))
        packed = _encode_codes(codes, 6)
        self.assertEqual(packed.tobytes(), bytes([0x21, 0x43])*32 + bytes([0xE4])*32)

    def test_constant_and_extreme_fp16_records_are_finite(self):
        values = np.full((32, 2, 8, 128), -3.5, dtype=np.float16)
        values[1::2, :, :, ::2] = np.finfo(np.float16).max
        values[1::2, :, :, 1::2] = np.finfo(np.float16).min
        fits = fit(values)
        for bits in (4, 6, 8):
            plan = np.full((8, 1, 2), bits, dtype=np.uint8)
            decoded = decode(encode(values, fits, plan), 32)
            self.assertTrue(np.isfinite(decoded).all())
            np.testing.assert_array_equal(decoded[::2], values[::2])

    def test_fit_shapes_sorted_corrections_and_fp16_scoring(self):
        self.assertEqual(set(self.fits), {4, 6, 8})
        flat = self.values.reshape(-1, 128)
        rows = np.arange(len(flat))[:, None]
        for bits, (codes, moments, indices) in self.fits.items():
            self.assertEqual(codes.shape, flat.shape)
            self.assertEqual(codes.dtype, np.uint8)
            self.assertTrue(np.all(codes < (1 << bits)))
            self.assertEqual(moments.shape, (len(flat), 2))
            self.assertEqual(moments.dtype, np.float16)
            self.assertTrue(np.isfinite(moments).all())
            self.assertTrue(np.all(moments[:, 1] >= 0))
            self.assertEqual(indices.shape, (len(flat), 2))
            self.assertEqual(indices.dtype, np.uint8)
            self.assertTrue(np.all(indices[:, 0] < indices[:, 1]))
            decoded = reconstruct(self.values, self.fits[bits], bits)
            np.testing.assert_array_equal(decoded[0].view(np.uint16), self.values[0].view(np.uint16))
            decoded_flat = decoded.reshape(-1, 128)
            np.testing.assert_array_equal(decoded_flat[rows, indices], flat[rows, indices])

    def test_full_adaptive_search_returns_decodable_fit(self):
        small = self.values[:1]
        candidate = fit(small, search="full")
        for bits in (4, 6, 8):
            decoded = reconstruct(small, candidate[bits], bits)
            self.assertTrue(np.isfinite(decoded).all())
            np.testing.assert_array_equal(decoded[0].view(np.uint16), small[0].view(np.uint16))

    def test_mixed_slot_round_trip_exact_row_zero_and_record_corrections(self):
        actual = decode(self.blob, len(self.values))
        np.testing.assert_array_equal(actual[0].view(np.uint16), self.values[0].view(np.uint16))
        expected = np.empty_like(actual)
        references = {bits: reconstruct(self.values, self.fits[bits], bits) for bits in (4, 6, 8)}
        for head in range(8):
            for side in range(2):
                bits = int(self.plan[head, 0, side])
                expected[:, side, head] = references[bits][:, side, head]
        np.testing.assert_array_equal(actual.view(np.uint16), expected.view(np.uint16))

        entries = 8 * (len(self.values) // 32) * 2
        record_counts = {bits: int(np.count_nonzero(self.plan == bits)) * 32 for bits in (4, 6, 8)}
        expected_size = 4096 + 4 * entries + sum(
            record_counts[bits] * {4: 76, 6: 108, 8: 140}[bits] for bits in (4, 6, 8)
        )
        self.assertEqual(len(self.blob), expected_size)
        self.assertEqual(
            self.blob[:4096], np.asarray(self.values[0], dtype="<f2").tobytes(order="C")
        )

        directory_start = 4096
        directory_end = directory_start + entries * 4
        offset = directory_end
        for entry, bits in enumerate(self.plan.reshape(-1)):
            tagged = struct.unpack_from("<I", self.blob, directory_start + entry * 4)[0]
            self.assertEqual(tagged & 0xFFFFFFFC, offset)
            self.assertEqual(tagged & 3, {4: 0, 6: 1, 8: 2}[int(bits)])
            offset += 32 * {4: 76, 6: 108, 8: 140}[int(bits)]
        self.assertEqual(offset, len(self.blob))

    def test_rejects_bad_shapes_plans_and_fit_tuples(self):
        with self.assertRaises(ValueError):
            fit(np.zeros((32, 2, 8, 127), dtype=np.float16))
        with self.assertRaises(ValueError):
            fit(np.full((32, 2, 8, 128), np.inf, dtype=np.float16))
        with self.assertRaises(ValueError):
            fit(self.values, search="unknown")
        with self.assertRaises(ValueError):
            reconstruct(self.values, self.fits[4], 5)
        with self.assertRaises(ValueError):
            encode(self.values, self.fits, np.zeros((8, 1, 2), dtype=np.uint8))
        bad_plan = self.plan.copy()
        bad_plan[0, 0, 0] = 5
        with self.assertRaises(ValueError):
            encode(self.values, self.fits, bad_plan)
        bad_fit = list(self.fits[4])
        bad_fit[2] = bad_fit[2].copy()
        bad_fit[2][0, 1] = bad_fit[2][0, 0]
        with self.assertRaises(ValueError):
            reconstruct(self.values, tuple(bad_fit), 4)
        bad_fit = list(self.fits[4])
        bad_fit[0] = bad_fit[0].copy()
        bad_fit[0][0, 0] = 16
        with self.assertRaises(ValueError):
            reconstruct(self.values, tuple(bad_fit), 4)

    def test_rejects_noncanonical_directory_and_trailing_bytes(self):
        for malformed in (b"", self.blob[:-1], self.blob + b"\0"):
            with self.assertRaises(ValueError):
                decode(malformed, 32)
        with self.assertRaises(ValueError):
            decode(self.blob, 31)

        first_tag = struct.unpack_from("<I", self.blob, 4096)[0]
        invalid_kind = bytearray(self.blob)
        struct.pack_into("<I", invalid_kind, 4096, (first_tag & 0xFFFFFFFC) | 3)
        with self.assertRaises(ValueError):
            decode(invalid_kind, 32)
        wrong_offset = bytearray(self.blob)
        struct.pack_into("<I", wrong_offset, 4096, first_tag + 4)
        with self.assertRaises(ValueError):
            decode(wrong_offset, 32)

    def test_rejects_noncanonical_moments_corrections_and_row_zero(self):
        first_offset = struct.unpack_from("<I", self.blob, 4096)[0] & 0xFFFFFFFC
        malformed_cases = []

        bad_scale = bytearray(self.blob)
        struct.pack_into("<H", bad_scale, first_offset + 2, 0xBC00)
        malformed_cases.append(bad_scale)

        bad_reserved = bytearray(self.blob)
        bad_reserved[first_offset + 5] = 1
        malformed_cases.append(bad_reserved)

        duplicate_channel = bytearray(self.blob)
        duplicate_channel[first_offset + 8] = duplicate_channel[first_offset + 4]
        malformed_cases.append(duplicate_channel)

        nonfinite_correction = bytearray(self.blob)
        struct.pack_into("<H", nonfinite_correction, first_offset + 6, 0x7C00)
        malformed_cases.append(nonfinite_correction)

        nonfinite_row_zero = bytearray(self.blob)
        struct.pack_into("<H", nonfinite_row_zero, 0, 0x7E00)
        malformed_cases.append(nonfinite_row_zero)

        for malformed in malformed_cases:
            with self.subTest(case=malformed[:8]):
                with self.assertRaises(ValueError):
                    decode(malformed, 32)


if __name__ == "__main__":
    unittest.main(verbosity=2)
