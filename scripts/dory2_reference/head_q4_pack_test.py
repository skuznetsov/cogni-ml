"""Focused CPU tests for the Dory2 output-head Q4_K sidecar packer."""
from __future__ import annotations

import mmap
import os
from pathlib import Path
import tempfile
import types
import unittest

import numpy as np

import head_q4_pack as packer


class HeadQ4PackTests(unittest.TestCase):
    def test_tensor_header_check_rejects_shape_type_and_payload_mismatches(self):
        good = types.SimpleNamespace(name="output.weight", dimensions=[3072, 131072],
                                     tensor_type=packer.GGML_TYPE_BF16,
                                     payload_bytes=packer.BF16_TENSOR_BYTES)
        packer._check_tensor(good, "output.weight", packer.GGML_TYPE_BF16,
                             packer.BF16_TENSOR_BYTES)
        for changed in (
            types.SimpleNamespace(**{**good.__dict__, "dimensions": [131072, 3072]}),
            types.SimpleNamespace(**{**good.__dict__, "tensor_type": packer.GGML_TYPE_F32}),
            types.SimpleNamespace(**{**good.__dict__, "payload_bytes": good.payload_bytes - 2}),
        ):
            with self.subTest(changed=changed):
                with self.assertRaises(ValueError):
                    packer._check_tensor(changed, "output.weight", packer.GGML_TYPE_BF16,
                                         packer.BF16_TENSOR_BYTES)

    def test_bf16_bit_reconstruction_and_sample_order(self):
        raw = np.asarray([0x3F80, 0xC000, 0x0000, 0x3F00], dtype="<u2").tobytes()
        with mmap.mmap(-1, len(raw)) as mapped:
            mapped.write(raw)
            values = packer._read_float_rows(mapped, 0, packer.GGML_TYPE_BF16, 0, 2, 2)
        np.testing.assert_array_equal(values, np.asarray([[1.0, -2.0], [0.0, 0.5]], dtype=np.float32))
        self.assertEqual(packer._sample_rows(10, 4), [0, 3, 6, 9])

    def test_hash_file_binds_full_file_and_tensor_range(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "source.bin"
            path.write_bytes(bytes(range(64)))
            whole, ranges = packer._hash_file(path, {"tensor": (8, 16)})
            import hashlib
            self.assertEqual(whole, hashlib.sha256(bytes(range(64))).hexdigest())
            self.assertEqual(ranges["tensor"], hashlib.sha256(bytes(range(8, 24))).hexdigest())

    def test_q4_block_decoder_and_gamma_imatrix(self):
        library = os.environ.get("DORY2_GGML_LIBRARY")
        if not library or not Path(library).is_file():
            self.skipTest("set DORY2_GGML_LIBRARY to run the local libggml CPU ABI check")
        source = packer.Q4Source(library)
        values = np.linspace(-1.0, 1.0, 2 * 512, dtype=np.float32).reshape(2, 512)
        importance = np.linspace(0.1, 3.0, 512, dtype=np.float32) ** 2
        plain = packer._quantize_batch(source, values, None)
        weighted = packer._quantize_batch(source, values, importance)
        self.assertEqual(len(plain), 2 * 2 * packer.Q4_BLOCK_BYTES)
        self.assertNotEqual(plain, weighted)
        native = source.decode(plain, values.shape)
        reference = packer.decode_q4k(plain, "Q4_K", values.shape)
        np.testing.assert_allclose(native, reference, rtol=0.0, atol=1e-6)
        with self.assertRaises(ValueError):
            packer._quantize_batch(source, values, np.zeros(512, dtype=np.float32))


if __name__ == "__main__":
    unittest.main()
