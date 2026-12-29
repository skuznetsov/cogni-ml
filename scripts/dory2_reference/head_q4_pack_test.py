"""Focused CPU tests for the Dory2 output-head Q4_K sidecar packer."""
from __future__ import annotations

import mmap
import os
from pathlib import Path
import hashlib
import json
import subprocess
import sys
import tempfile
import types
import unittest

import numpy as np

import head_q4_pack as packer


class HeadQ4PackTests(unittest.TestCase):
    def test_result_norm_importance_matches_independent_formula_and_f32_bytes(self):
        energy = [0.0, 4.0, 8.0, 12.0]
        for damping in (0.0, 0.5):
            with self.subTest(damping=damping):
                weights = packer._result_norm_importance(energy, damping, width=4)
                mean = sum(energy) / len(energy)
                expected = np.asarray([
                    max(1e-8, damping + (1.0 - damping) * (value / mean))
                    for value in energy
                ], dtype="<f4")
                np.testing.assert_array_equal(weights, expected)
                self.assertEqual(weights.dtype, np.dtype("float32"))
                self.assertTrue(np.isfinite(weights).all())
                self.assertTrue(np.all(weights > 0.0))
                self.assertEqual(
                    hashlib.sha256(weights.astype("<f4", copy=False).tobytes()).hexdigest(),
                    hashlib.sha256(expected.tobytes()).hexdigest(),
                )
        self.assertNotEqual(
            packer._result_norm_importance(energy, 0.0, width=4).tobytes(),
            packer._result_norm_importance(energy, 0.5, width=4).tobytes(),
        )

    def test_result_norm_floor_and_all_zero_rejection(self):
        weights = packer._result_norm_importance([1.0, 0.0, 0.0, 0.0], 0.0, width=4)
        self.assertEqual(float(weights[1]), np.float32(1e-8))
        for energy in ([], [0.0] * 4):
            with self.subTest(energy=energy), self.assertRaises(ValueError):
                packer._result_norm_importance(energy, 0.0, width=4)

    def test_result_norm_rejects_bad_rank_length_values_damping_and_overflow(self):
        bad_energies = (
            [[1.0, 2.0, 3.0, 4.0]],
            [1.0, 2.0, 3.0],
            [1.0, True, 3.0, 4.0],
            [1.0, -1.0, 3.0, 4.0],
            [1.0, float("nan"), 3.0, 4.0],
            [1.0, float("inf"), 3.0, 4.0],
            [1.7e308, 1.7e308, 0.0, 0.0],
        )
        for energy in bad_energies:
            with self.subTest(energy=energy), self.assertRaises(ValueError):
                packer._result_norm_importance(energy, 0.0, width=4)
        for damping in (-0.01, 1.01, float("nan"), float("inf"), True):
            with self.subTest(damping=damping), self.assertRaises(ValueError):
                packer._result_norm_importance([1.0, 2.0, 3.0, 4.0], damping, width=4)

    def test_reads_collect_activations_shape_hash_count_and_optional_source_hash(self):
        source_sha = "a" * 64
        document = {
            "output": {"count": 23, "energy": [0, 4, 8, 12]},
            "source_gguf_sha256": source_sha,
            "prompts": [{"name": "fixture", "rows": 23}],
        }
        raw = json.dumps(document, separators=(",", ":")).encode("utf-8")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "moments.json"
            path.write_bytes(raw)
            count, energy, moments_sha, declared_source_sha = packer._read_result_norm_moments(
                path, width=4
            )
        self.assertEqual(count, 23)
        np.testing.assert_array_equal(energy, np.asarray([0.0, 4.0, 8.0, 12.0]))
        self.assertEqual(moments_sha, hashlib.sha256(raw).hexdigest())
        self.assertEqual(declared_source_sha, source_sha)

    def test_moments_json_rejects_duplicate_keys_wrong_shape_bad_numbers_and_bad_source_hash(self):
        invalid = (
            b'{"output":{"count":1,"count":2,"energy":[1,2,3,4]}}',
            b'{"output":{"count":1,"energy":[[1,2,3,4]]}}',
            b'{"output":{"count":true,"energy":[1,2,3,4]}}',
            b'{"output":{"count":1,"energy":[1,-2,3,4]}}',
            b'{"output":{"count":1,"energy":[1,2,3]}}',
            b'{"output":{"count":1,"energy":[1,2,3,4,5]}}',
            b'{"output":{"count":1,"energy":[1,NaN,3,4]}}',
            b'{"output":{"count":1,"energy":[1,1e309,3,4]}}',
            b'{"output":{"count":1,"energy":[0,0,0,0]}}',
            b'{"output":{"count":1,"energy":[]}}',
            b'{"output":{"count":0,"energy":[1,2,3,4]}}',
            b'{"output":{"count":1.0,"energy":[1,2,3,4]}}',
            b'{"output":{"count":1,"energy":[1,2,3,4]},"source_gguf_sha256":false}',
            b'{"output":{"count":1,"energy":[1,2,3,4]},"source_gguf_sha256":null}',
            b'{"output":{"count":1,"energy":[1,2,3,4]},"source_gguf_sha256":"wrong"}',
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "moments.json"
            for raw in invalid:
                with self.subTest(raw=raw):
                    path.write_bytes(raw)
                    with self.assertRaises(ValueError):
                        packer._read_result_norm_moments(path, width=4)

    def test_optional_moments_source_hash_is_bound_to_bf16_source(self):
        source_sha = "a" * 64
        packer._check_moments_source(None, source_sha)
        packer._check_moments_source(source_sha, source_sha)
        with self.assertRaises(ValueError):
            packer._check_moments_source("b" * 64, source_sha)

    def test_importance_arguments_keep_legacy_modes_and_reject_misuse(self):
        self.assertEqual(
            packer._importance_arguments(types.SimpleNamespace(importance="none")),
            ("none", None, 0.0),
        )
        self.assertEqual(
            packer._importance_arguments(types.SimpleNamespace(importance="gamma2")),
            ("gamma2", None, 0.0),
        )
        for args in (
            types.SimpleNamespace(importance="other"),
            types.SimpleNamespace(importance="result_norm"),
            types.SimpleNamespace(importance="none", damping=0.0),
            types.SimpleNamespace(importance="gamma2", moments="stats.json"),
        ):
            with self.subTest(args=args), self.assertRaises(ValueError):
                packer._importance_arguments(args)
        mode, moments, damping = packer._importance_arguments(types.SimpleNamespace(
            importance="result_norm", moments=Path("stats.json"), damping=0.5
        ))
        self.assertEqual((mode, moments, damping), ("result_norm", Path("stats.json"), 0.5))

    def test_result_norm_quantization_record_binds_count_damping_and_hashes(self):
        weights = packer._result_norm_importance([0.0, 4.0, 8.0, 12.0], 0.5, width=4)
        raw = b'{"output":{"count":23,"energy":[0,4,8,12]}}'
        record = packer._result_norm_quantization_record(
            23, 0.5, hashlib.sha256(raw).hexdigest(), weights
        )
        self.assertEqual(record["importance"], "result_norm")
        self.assertIn("mean(energy)", record["importance_method"])
        self.assertEqual(record["importance_count"], 23)
        self.assertEqual(record["importance_damping"], 0.5)
        self.assertEqual(record["importance_moments_sha256"], hashlib.sha256(raw).hexdigest())
        self.assertEqual(
            record["importance_f32_sha256"],
            hashlib.sha256(weights.astype("<f4", copy=False).tobytes()).hexdigest(),
        )

    def test_cli_help_exposes_result_norm_inputs(self):
        result = subprocess.run(
            [sys.executable, str(Path(packer.__file__).resolve()), "--help"],
            check=True, capture_output=True, text=True,
        )
        self.assertIn("result_norm", result.stdout)
        self.assertIn("--moments", result.stdout)
        self.assertIn("--damping", result.stdout)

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
