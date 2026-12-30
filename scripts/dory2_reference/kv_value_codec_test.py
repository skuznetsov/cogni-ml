"""Offline checks for the mixed Dory2 V-value payload codec."""

import os
import unittest
from pathlib import Path

import numpy as np

from kv_value_codec import pack, packed_size, unpack


CAPTURE_ROOT = Path(os.environ["DORY2_KV_CAPTURE"]) if os.environ.get("DORY2_KV_CAPTURE") else None
ENCODED = CAPTURE_ROOT / "encoded" if CAPTURE_ROOT is not None else None


def synthetic_records(rows, heads):
    p8 = np.zeros((rows, heads, 144), dtype=np.uint8)
    p8[..., 136:140] = 255
    p4 = np.zeros((rows, heads, 72), dtype=np.uint8)
    return p8, p4


class KVValueCodecTests(unittest.TestCase):
    def test_mixed_roundtrip_unsorted_exceptions_and_page_offsets(self):
        rows, heads, n = 17, 3, 2
        p8, p4 = synthetic_records(rows, heads)
        original = (np.arange(rows * heads * 128, dtype=np.int32) % 2000 - 1000)
        original = (original.astype(np.float32) / 16).astype(np.float16).reshape(rows, heads, 128)
        donor = np.zeros_like(original)
        modes = (np.arange(rows * heads, dtype=np.uint8).reshape(rows, heads) % 3)
        indices = np.empty((rows, heads, n), dtype=np.uint8)
        indices[...] = (127, 0)

        payload = pack(p8, p4, original, modes, indices)
        self.assertEqual(len(payload), packed_size(modes, n))
        got = unpack(payload, donor)
        expected = np.zeros_like(original)
        expected[modes == 2] = original[modes == 2]
        for row, head in np.argwhere(modes == 1):
            expected[row, head, indices[row, head]] = original[row, head, indices[row, head]]
        np.testing.assert_array_equal(got.view(np.uint16), expected.view(np.uint16))

    def test_unused_exception_indices_are_ignored(self):
        p8, p4 = synthetic_records(2, 2)
        original = np.ones((2, 2, 128), dtype=np.float16)
        modes = np.zeros((2, 2), dtype=np.uint8)
        indices = np.full((2, 2, 2), 255, dtype=np.uint16)
        payload = pack(p8, p4, original, modes, indices)
        self.assertEqual(len(payload), packed_size(modes, 2))
        self.assertEqual(unpack(payload, np.zeros_like(original)).shape, original.shape)

    def test_rejects_invalid_shapes_modes_and_selected_exceptions(self):
        p8, p4 = synthetic_records(2, 2)
        original = np.ones((2, 2, 128), dtype=np.float16)
        modes = np.zeros((2, 2), dtype=np.uint8)
        indices = np.zeros((2, 2, 2), dtype=np.uint8)
        with self.assertRaises(ValueError):
            pack(p8[:, :, :-1], p4, original, modes, indices)
        with self.assertRaises(ValueError):
            pack(p8, p4, original, np.full_like(modes, 3), indices)
        modes[0, 0] = 1
        with self.assertRaises(ValueError):
            pack(p8, p4, original, modes, indices)
        indices[0, 0] = (0, 128)
        with self.assertRaises(ValueError):
            pack(p8, p4, original, modes, indices)

    def test_rejects_malformed_payload_header_map_offsets_and_donor(self):
        p8, p4 = synthetic_records(11, 3)
        original = np.zeros((11, 3, 128), dtype=np.float16)
        modes = np.zeros((11, 3), dtype=np.uint8)
        payload = pack(p8, p4, original, modes, np.empty((11, 3, 0), dtype=np.uint8))
        donor = np.zeros_like(original)
        for damaged in (b"", b"bad" + payload[3:], payload[:-1]):
            with self.assertRaises(ValueError):
                unpack(damaged, donor)
        damaged = bytearray(payload)
        damaged[16] |= 3
        with self.assertRaises(ValueError):
            unpack(damaged, donor)
        damaged = bytearray(payload)
        map_bytes = (modes.size + 3) // 4
        damaged[16 + map_bytes + 4] ^= 1
        with self.assertRaises(ValueError):
            unpack(damaged, donor)
        with self.assertRaises(ValueError):
            unpack(payload, donor[:, :, :127])

        p8[0, 0, 136:140] = (5, 4, 255, 255)
        malformed_p8 = pack(p8, p4, original, modes, np.empty((11, 3, 0), dtype=np.uint8))
        with self.assertRaises(ValueError):
            unpack(malformed_p8, donor)

        p8, p4 = synthetic_records(1, 1)
        p4_modes = np.ones((1, 1), dtype=np.uint8)
        p4_indices = np.array([[[3, 9]]], dtype=np.uint8)
        p4_payload = bytearray(pack(p8, p4, np.ones((1, 1, 128), dtype=np.float16),
                                    p4_modes, p4_indices))
        body_start = 16 + 1 + 4
        p4_payload[body_start + 72 + 3] = p4_payload[body_start + 72]
        with self.assertRaises(ValueError):
            unpack(p4_payload, np.zeros((1, 1, 128), dtype=np.float16))

    @unittest.skipUnless(ENCODED is not None, "set DORY2_KV_CAPTURE to run the next118 fixture check")
    def test_native_p8_and_p4x0_match_one_cold_slot_bitwise(self):
        assert CAPTURE_ROOT is not None and ENCODED is not None
        rows = 3072
        target = 2
        donor_slot = 5
        p8 = np.fromfile(ENCODED / f"slot{target}.p8.packed", dtype=np.uint8)
        p8 = p8.reshape(rows, 16, 144)[:, 8:, :].copy()
        self.assertTrue(np.any(p8[..., 136:140] != 255))
        p4 = np.fromfile(ENCODED / f"slot{target}.p4x0.packed", dtype=np.uint8)
        p4 = p4.reshape(rows, 16, 72)[:, 8:, :].copy()
        original = np.fromfile(CAPTURE_ROOT / f"slot{target}.kv", dtype="<f2")
        original = original.reshape(4096, 2, 8, 128)[:rows, 1].copy()
        p8_expected = np.fromfile(ENCODED / f"slot{target}.p8.f16", dtype="<f2")
        p8_expected = p8_expected.reshape(rows, 16, 128)[:, 8:, :].copy()
        p4_expected = np.fromfile(ENCODED / f"slot{target}.p4x0.f16", dtype="<f2")
        p4_expected = p4_expected.reshape(rows, 16, 128)[:, 8:, :].copy()
        donor = np.fromfile(ENCODED / f"slot{donor_slot}.p8.f16", dtype="<f2")
        donor = donor.reshape(rows, 16, 128)[:, 8:, :].copy()

        modes = np.zeros((rows, 8), dtype=np.uint8)
        modes[:, ::2] = 1
        indices = np.empty((rows, 8, 0), dtype=np.uint8)
        payload = pack(p8, p4, original, modes, indices)
        self.assertEqual(len(payload), packed_size(modes, 0))
        actual = unpack(payload, donor)
        expected = p8_expected.copy()
        expected[:, ::2] = p4_expected[:, ::2]
        np.testing.assert_array_equal(actual.view(np.uint16), expected.view(np.uint16))


if __name__ == "__main__":
    unittest.main()
