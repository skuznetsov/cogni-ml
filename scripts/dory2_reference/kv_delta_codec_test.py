"""CPU checks for the canonical paged mixed Dory2 V codec."""

from __future__ import annotations

import os
import struct
import unittest
from pathlib import Path

import numpy as np

from kv_delta_codec import pack, packed_size, unpack
from kv_value_codec import _decode_p4, _decode_p8


CAPTURE_ROOT = Path(os.environ["DORY2_KV_CAPTURE"]) if os.environ.get("DORY2_KV_CAPTURE") else None
ENCODED = CAPTURE_ROOT / "encoded" if CAPTURE_ROOT is not None else None


def synthetic_inputs(rows: int):
    rng = np.random.default_rng(173)
    p8 = np.zeros((rows, 8, 144), dtype=np.uint8)
    p8[..., 136:140] = 255
    p4 = np.zeros((rows, 8, 72), dtype=np.uint8)
    p4[..., 4:8] = np.frombuffer(np.float32(0.125).tobytes(), dtype=np.uint8)
    p4[..., 8:] = rng.integers(0, 256, size=p4[..., 8:].shape, dtype=np.uint8)
    original = rng.normal(0, 0.75, size=(rows, 8, 128)).astype(np.float16)
    donor = rng.normal(0, 0.5, size=(rows, 8, 128)).astype(np.float16)
    modes = np.arange(rows * 8, dtype=np.uint8).reshape(rows, 8) % 3
    counts = np.zeros_like(modes)
    indices = np.full((rows, 8, 8), 255, dtype=np.uint8)
    for vector in np.flatnonzero(modes.reshape(-1) == 1):
        row, head = divmod(int(vector), 8)
        count = (vector // 3) % 9
        counts[row, head] = count
        indices[row, head, :count] = (np.arange(count, dtype=np.uint16) * 13 + vector) % 128
    return p8, p4, original, donor, modes, indices, counts


def reference_decode(p8, p4, original, donor, modes, indices, counts):
    expected = np.empty_like(original)
    for row in range(modes.shape[0]):
        for head in range(8):
            mode = int(modes[row, head])
            if mode == 0:
                expected[row, head] = _decode_p8(memoryview(p8[row, head]))
            elif mode == 2:
                expected[row, head] = original[row, head]
            else:
                n = int(counts[row, head])
                native = bytearray(p4[row, head].tobytes())
                original_bits = original[row, head].view(np.uint16)
                for channel_value in indices[row, head, :n]:
                    channel = int(channel_value)
                    native.append(channel)
                    native.extend(int(original_bits[channel]).to_bytes(2, "little"))
                expected[row, head] = _decode_p4(memoryview(native), donor[row, head], n)
    return expected


class KVDeltaCodecTests(unittest.TestCase):
    def test_mixed_variable_patch_roundtrip_and_reference_parity(self):
        p8, p4, original, donor, modes, indices, counts = synthetic_inputs(10)
        payload = pack(p8, p4, original, modes, indices, counts)
        self.assertEqual(len(payload), packed_size(modes, counts))
        self.assertEqual(struct.unpack_from("<4sIII", payload), (b"DVV2", 80, 64, 0))
        page_offsets = struct.unpack_from("<2I", payload, 16)
        self.assertTrue(all(offset % 16 == 0 for offset in page_offsets))
        self.assertLess(page_offsets[0], page_offsets[1])
        expected = reference_decode(p8, p4, original, donor, modes, indices, counts)
        actual = unpack(payload, donor)
        np.testing.assert_array_equal(actual.view(np.uint16), expected.view(np.uint16))

    def test_descriptor_directory_and_grouped_pages_are_canonical(self):
        p8, p4, original, donor, modes, indices, counts = synthetic_inputs(9)
        payload = pack(p8, p4, original, modes, indices, counts)
        vectors = modes.size
        page_count = (vectors + 63) // 64
        descriptor_start = 16 + page_count * 4
        descriptor_end = descriptor_start + vectors * 2
        page_start = struct.unpack_from(f"<{page_count}I", payload, 16)[0]
        self.assertEqual(page_start, (descriptor_end + 15) & ~15)
        self.assertEqual(payload[descriptor_end:page_start], bytes(page_start - descriptor_end))

        descriptors = struct.unpack_from(f"<{vectors}H", payload, descriptor_start)
        tags = [descriptor >> 12 for descriptor in descriptors]
        groups = [0 if tag == 15 else 1 if tag == 14 else 2 for tag in tags]
        self.assertEqual(set(groups), {0, 1, 2})
        # The descriptor table is vector ordered; packed records are group ordered.
        # unpack validates each descriptor's word offset against the canonical page walk.
        np.testing.assert_array_equal(unpack(payload, donor).shape, original.shape)

    def test_rejects_malformed_header_directory_records_and_padding(self):
        p8, p4, original, donor, modes, indices, counts = synthetic_inputs(1)
        modes.fill(0)
        modes.reshape(-1)[:3] = (0, 2, 1)
        counts.fill(0)
        counts.reshape(-1)[2] = 1
        indices.fill(255)
        indices.reshape(-1, 8)[2, 0] = 7
        valid = pack(p8, p4, original, modes, indices, counts)
        descriptor_start = 20
        descriptors_end = descriptor_start + 16
        page_start = (descriptors_end + 15) & ~15
        descriptor0 = struct.unpack_from("<H", valid, descriptor_start)[0]
        descriptor1 = struct.unpack_from("<H", valid, descriptor_start + 2)[0]
        descriptor2 = struct.unpack_from("<H", valid, descriptor_start + 4)[0]
        page_offset = struct.unpack_from("<I", valid, 16)[0]

        damaged = bytearray(valid)
        damaged[:4] = b"NOPE"
        with self.assertRaises(ValueError):
            unpack(damaged, donor)
        damaged = bytearray(valid)
        damaged[12] = 1
        with self.assertRaises(ValueError):
            unpack(damaged, donor)
        damaged = bytearray(valid)
        damaged[descriptors_end] = 1
        with self.assertRaises(ValueError):
            unpack(damaged, donor)
        damaged = bytearray(valid)
        struct.pack_into("<I", damaged, 16, page_offset + 4)
        with self.assertRaises(ValueError):
            unpack(damaged, donor)
        damaged = bytearray(valid)
        struct.pack_into("<H", damaged, descriptor_start, (9 << 12) | (descriptor0 & 0x0FFF))
        with self.assertRaises(ValueError):
            unpack(damaged, donor)
        damaged = bytearray(valid)
        # Tags are intentionally interleaved in descriptor order; this must still decode.
        self.assertEqual(unpack(valid, donor).shape, original.shape)
        # Move exact before P8 in the physical page by swapping their offsets.
        struct.pack_into("<H", damaged, descriptor_start, (15 << 12) | (descriptor1 & 0x0FFF))
        struct.pack_into("<H", damaged, descriptor_start + 2, (14 << 12) | (descriptor0 & 0x0FFF))
        with self.assertRaises(ValueError):
            unpack(damaged, donor)
        damaged = bytearray(valid)
        delta_offset = descriptor2 & 0x0FFF
        damaged[page_start + delta_offset * 4 + 75] = 1
        with self.assertRaises(ValueError):
            unpack(damaged, donor)
        damaged = bytearray(valid)
        damaged[-1] = 1
        with self.assertRaises(ValueError):
            unpack(damaged, donor)
        with self.assertRaises(ValueError):
            unpack(valid + b"\0", donor)
        with self.assertRaises(ValueError):
            unpack(valid, donor[:, :, :127])
        bad_donor = donor.copy()
        bad_donor[0, 0, 0] = np.inf
        with self.assertRaises(ValueError):
            unpack(valid, bad_donor)

    def test_rejects_invalid_counts_shapes_and_patch_lists(self):
        p8, p4, original, _, modes, indices, counts = synthetic_inputs(1)
        with self.assertRaises(ValueError):
            packed_size(modes, counts.astype(np.uint16))
        bad_counts = counts.copy()
        bad_counts[0, 0] = 1
        with self.assertRaises(ValueError):
            packed_size(modes, bad_counts)
        bad_counts = counts.copy()
        bad_counts[0, 1] = 9
        with self.assertRaises(ValueError):
            packed_size(modes, bad_counts)
        bad_indices = indices.copy()
        delta = tuple(np.argwhere(modes == 1)[0])
        counts[delta] = 2
        bad_indices[delta][0:2] = (3, 3)
        with self.assertRaises(ValueError):
            pack(p8, p4, original, modes, bad_indices, counts)
        with self.assertRaises(ValueError):
            pack(p8, p4, original, modes, indices[:, :, :7], counts)

    @unittest.skipUnless(
        ENCODED is not None and (ENCODED / "slot2.p8.packed").is_file(),
        "set DORY2_KV_CAPTURE to the next118 English capture",
    )
    def test_next118_english_mixed_payload_matches_reference_v(self):
        assert CAPTURE_ROOT is not None and ENCODED is not None
        rows = 72  # Crosses the 64-vector page boundary with eight heads.
        target, donor_slot = 2, 5
        p8 = np.fromfile(ENCODED / f"slot{target}.p8.packed", dtype=np.uint8)
        p8 = p8.reshape(3072, 16, 144)[:rows, 8:, :].copy()
        p4 = np.fromfile(ENCODED / f"slot{target}.p4x0.packed", dtype=np.uint8)
        p4 = p4.reshape(3072, 16, 72)[:rows, 8:, :].copy()
        original = np.fromfile(CAPTURE_ROOT / f"slot{target}.kv", dtype="<f2")
        original = original.reshape(4096, 2, 8, 128)[:rows, 1].copy()
        donor = np.fromfile(ENCODED / f"slot{donor_slot}.p8.f16", dtype="<f2")
        donor = donor.reshape(3072, 16, 128)[:rows, 8:, :].copy()
        p8_reference = np.fromfile(ENCODED / f"slot{target}.p8.f16", dtype="<f2")
        p8_reference = p8_reference.reshape(3072, 16, 128)[:rows, 8:, :].copy()
        delta_reference = np.fromfile(ENCODED / f"slot{target}.p4x0.f16", dtype="<f2")
        delta_reference = delta_reference.reshape(3072, 16, 128)[:rows, 8:, :].copy()

        flat = np.arange(rows * 8)
        modes = np.zeros((rows, 8), dtype=np.uint8)
        modes.reshape(-1)[flat % 5 == 1] = 1
        modes.reshape(-1)[flat % 5 == 2] = 2
        counts = np.zeros_like(modes)
        indices = np.full((rows, 8, 8), 255, dtype=np.uint8)
        variable_counts = (0, 1, 3, 8, 2, 5, 4)
        for vector in np.flatnonzero(modes.reshape(-1) == 1):
            row, head = divmod(int(vector), 8)
            count = variable_counts[vector % len(variable_counts)]
            counts[row, head] = count
            indices[row, head, :count] = (np.arange(count, dtype=np.uint16) * 17 + vector) % 128

        actual = unpack(pack(p8, p4, original, modes, indices, counts), donor)
        expected = reference_decode(p8, p4, original, donor, modes, indices, counts)
        np.testing.assert_array_equal(actual.view(np.uint16), expected.view(np.uint16))
        np.testing.assert_array_equal(_decode_all_p8(p8).view(np.uint16), p8_reference.view(np.uint16))
        np.testing.assert_array_equal(_decode_all_p4(p4, donor).view(np.uint16), delta_reference.view(np.uint16))


def _decode_all_p8(records):
    return np.stack([_decode_p8(memoryview(record)) for record in records.reshape(-1, 144)]).reshape(
        records.shape[0], 8, 128
    )


def _decode_all_p4(records, donor):
    flat_donor = donor.reshape(-1, 128)
    decoded = [_decode_p4(memoryview(record), flat_donor[index], 0)
               for index, record in enumerate(records.reshape(-1, 72))]
    return np.stack(decoded).reshape(records.shape[0], 8, 128)


if __name__ == "__main__":
    unittest.main()
