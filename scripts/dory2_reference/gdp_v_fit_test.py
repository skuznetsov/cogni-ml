"""CPU falsifiers for activation-aware standard Q4_K GDP V fitting."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import tempfile
import unittest

import numpy as np

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "gdp_v_fit.cpp"
WIDTH = 3072
BLOCK_BYTES = 144
ROW_BYTES = (WIDTH // 256) * BLOCK_BYTES


def q4_fixture(codes: np.ndarray) -> bytes:
    """Create valid standard Q4_K with d=1/16, unit group scales, zero mins."""
    rows = codes.shape[0]
    raw = bytearray(rows * ROW_BYTES)
    for row in range(rows):
        for block in range(WIDTH // 256):
            off = row * ROW_BYTES + block * BLOCK_BYTES
            raw[off:off + 4] = np.asarray([1 / 16, 0], dtype="<f2").tobytes()
            raw[off + 4:off + 8] = bytes([1, 1, 1, 1])
            raw[off + 12:off + 16] = bytes([1, 1, 1, 1])
            for group in range(8):
                g = block * 8 + group
                for k in range(32):
                    byte = off + 16 + (group // 2) * 32 + k
                    q = int(codes[row, g * 32 + k])
                    shift = (group & 1) * 4
                    raw[byte] = (raw[byte] & (0xF0 if shift == 0 else 0x0F)) | (q << shift)
    return bytes(raw)


def decode_q4(raw: bytes, rows: int) -> np.ndarray:
    """Independent scalar decode of the standard Q4_K payload layout."""
    out = np.empty((rows, WIDTH), dtype=np.float32)
    for row in range(rows):
        for block in range(WIDTH // 256):
            off = row * ROW_BYTES + block * BLOCK_BYTES
            d, dmin = np.frombuffer(raw, dtype="<f2", count=2, offset=off).astype("f4")
            s = raw[off + 4:off + 16]
            for group in range(8):
                if group < 4:
                    sc, mn = s[group] & 63, s[group + 4] & 63
                else:
                    k = group - 4
                    sc = ((s[k] >> 6) << 4) | (s[8 + k] & 15)
                    mn = ((s[4 + k] >> 6) << 4) | (s[8 + k] >> 4)
                for k in range(32):
                    packed = raw[off + 16 + (group // 2) * 32 + k]
                    q = (packed >> ((group & 1) * 4)) & 15
                    out[row, block * 256 + group * 32 + k] = np.float32(
                        np.float32(np.float32(d) * np.float32(sc) * np.float32(q))
                        - np.float32(np.float32(dmin) * np.float32(mn)))
    return out


def as_bf16_bytes(a: np.ndarray) -> bytes:
    a = np.asarray(a, dtype=np.float32)
    bits = a.view(np.uint32)
    rounded = bits + np.uint32(0x7FFF) + ((bits >> 16) & 1)
    return (rounded >> 16).astype("<u2").tobytes()


def make_activations(rows: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    latent = rng.normal(size=(rows, 32)).astype(np.float32)
    group = np.arange(WIDTH // 32)
    # Three adjacent 32-column groups share a latent factor. The fitter must
    # carry residual changes between groups instead of treating channels alone.
    factors = np.repeat((group // 3) % latent.shape[1], 32)
    return (latent[:, factors] + np.float32(0.06) *
            rng.normal(size=(rows, WIDTH)).astype(np.float32)).astype(np.float32)


def fit_binary(root: Path) -> Path:
    binary = root / "gdp_v_fit_test_bin"
    command = ["clang++", "-std=c++17", "-O3", str(SOURCE), "-o", str(binary)]
    if os.uname().sysname == "Darwin":
        command += ["-DACCELERATE_NEW_LAPACK", "-framework", "Accelerate"]
    subprocess.run(command, check=True, capture_output=True, text=True)
    return binary


def run_fit(binary: Path, root: Path, rows: int, q4: bytes, weight: np.ndarray,
            activations: np.ndarray, *, ridge: float = 0.15, passes: int = 3,
            anchor: str = "plain", output_name: str = "fit.q4") -> tuple[subprocess.CompletedProcess, Path]:
    bf16_path = root / "weight.bf16"
    q4_path = root / "naive.q4"
    act_path = root / "activations.f32"
    output_path = root / output_name
    bf16_path.write_bytes(as_bf16_bytes(weight))
    q4_path.write_bytes(q4)
    act_path.write_bytes(np.asarray(activations, dtype="<f4").tobytes())
    result = subprocess.run(
        [str(binary), "--bf16", str(bf16_path), "--naive-q4", str(q4_path),
         "--activations", str(act_path), "--output-q4", str(output_path),
         "--rows", str(rows), "--passes", str(passes), "--ridge", str(ridge),
         "--anchor", anchor, "--threads", "2"], capture_output=True, text=True)
    return result, output_path


class GDPVFitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scratch = tempfile.TemporaryDirectory(prefix="gdp-v-fit-test-")
        cls.root = Path(cls.scratch.name)
        cls.binary = fit_binary(cls.root)

    @classmethod
    def tearDownClass(cls):
        cls.scratch.cleanup()

    def test_correlated_projection_is_monotone_and_payload_is_standard_q4k(self):
        rows = 2
        codes = np.full((rows, WIDTH), 8, dtype=np.uint8)
        q4 = q4_fixture(codes)
        base = decode_q4(q4, rows)
        move = np.full_like(base, np.float32(1 / 16))
        weight = base + move
        train = make_activations(128, 50)
        heldout = make_activations(128, 51)

        result, output_path = run_fit(self.binary, Path(self.temp.name), rows, q4,
                                      weight, train)
        self.assertEqual(result.returncode, 0, result.stderr)
        fitted = output_path.read_bytes()
        self.assertEqual(len(fitted), rows * ROW_BYTES)
        decoded = decode_q4(fitted, rows)
        before_train = np.square(train @ (weight - base).T, dtype=np.float64).sum()
        after_train = np.square(train @ (weight - decoded).T, dtype=np.float64).sum()
        self.assertLess(after_train, before_train * 0.9)
        pass_token = next(part for part in result.stdout.split()
                          if part.startswith("train_mse_passes="))
        pass_losses = np.asarray([float(v) for v in pass_token.split("=", 1)[1].split(",")])
        self.assertTrue(np.all(np.diff(pass_losses) <= 1e-5 * np.maximum(1, pass_losses[:-1])),
                        result.stdout)
        before_holdout = np.square(heldout @ (weight - base).T, dtype=np.float64).sum()
        after_holdout = np.square(heldout @ (weight - decoded).T, dtype=np.float64).sum()
        self.assertLessEqual(after_holdout, before_holdout * 1.05)

        # Recompute the loss from the serialized file, independently of
        # the incremental residual held by the optimizer.
        for off in range(0, len(q4), BLOCK_BYTES):
            self.assertEqual(q4[off:off + 16], fitted[off:off + 16])
        np.testing.assert_allclose(pass_losses[-1], after_train / (rows * len(train)),
                                   rtol=2e-4, atol=1e-6)

    def test_both_nibbles_high_scales_and_minima(self):
        # First four groups use scale 1 and minimum 2. Last four use
        # scale 17 and minimum 18, with high bits in the first descriptors.
        raw = bytearray(q4_fixture(np.full((1, WIDTH), 3, dtype=np.uint8)))
        for start in range(0, len(raw), BLOCK_BYTES):
            raw[start:start + 4] = np.asarray([1 / 32, 1 / 32], dtype="<f2").tobytes()
            raw[start + 4:start + 16] = bytes([65] * 4 + [66] * 4 + [33] * 4)
        q4 = bytes(raw)
        weight = decode_q4(q4, 1)
        probes = [0, 31, 32, 63, 127, 128, 159, 160, 224, 255, 256, WIDTH - 1]
        x = np.zeros((len(probes), WIDTH), dtype=np.float32)
        for i, col in enumerate(probes):
            x[i, col] = 1
            weight[0, col] += (1 if col % 256 < 128 else 17) / 32
        result, output = run_fit(self.binary, Path(self.temp.name), 1, q4, weight, x,
                                 anchor="bf16", passes=1, ridge=12)
        self.assertEqual(result.returncode, 0, result.stderr)
        np.testing.assert_array_equal(decode_q4(output.read_bytes(), 1), weight)

    def test_bf16_anchor_follows_teacher_when_plain_anchor_shrinks(self):
        rows = 1
        q4 = q4_fixture(np.full((rows, WIDTH), 8, dtype=np.uint8))
        base = decode_q4(q4, rows)
        weight = base.copy()
        weight[:, :4] += np.float32(1 / 16)
        x = np.zeros((128, WIDTH), dtype=np.float32)
        x[:, :4] = np.random.default_rng(732).normal(size=(128, 4)).astype(np.float32)
        plain, plain_path = run_fit(self.binary, Path(self.temp.name), rows, q4,
                                    weight, x, ridge=2.0, passes=1,
                                    anchor="plain", output_name="plain.q4")
        teacher, teacher_path = run_fit(self.binary, Path(self.temp.name), rows, q4,
                                        weight, x, ridge=2.0, passes=1,
                                        anchor="bf16", output_name="teacher.q4")
        self.assertEqual(plain.returncode, 0, plain.stderr)
        self.assertEqual(teacher.returncode, 0, teacher.stderr)
        plain_fit = decode_q4(plain_path.read_bytes(), rows)
        teacher_fit = decode_q4(teacher_path.read_bytes(), rows)
        self.assertEqual(plain_fit.tobytes(), base.tobytes())
        self.assertEqual(teacher_fit.tobytes(), weight.tobytes())
        self.assertIn("anchor=bf16", teacher.stdout)
        plain_loss = np.square(x @ (weight - plain_fit).T, dtype=np.float64).sum()
        teacher_loss = np.square(x @ (weight - teacher_fit).T, dtype=np.float64).sum()
        self.assertLess(teacher_loss, plain_loss * 1e-8)

    def test_bad_lengths_and_nonfinite_inputs_fail_without_output(self):
        rows = 1
        weight = np.full((rows, WIDTH), 0.5, dtype=np.float32)
        q4 = q4_fixture(np.full((rows, WIDTH), 8, dtype=np.uint8))
        x = make_activations(8, 71)
        root = Path(self.temp.name)

        result, output = run_fit(self.binary, root, rows, q4[:-1], weight, x,
                                 output_name="bad-q4.out")
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(output.exists())

        result, output = run_fit(self.binary, root, rows, q4, weight, x.reshape(-1)[:-1],
                                 output_name="bad-activation.out")
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(output.exists())

        bad_x = x.copy()
        bad_x[0, 0] = np.nan
        result, output = run_fit(self.binary, root, rows, q4, weight, bad_x,
                                 output_name="nan-activation.out")
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(output.exists())

        bad_q4 = bytearray(q4)
        bad_q4[0:2] = np.asarray([np.nan], dtype="<f2").tobytes()
        result, output = run_fit(self.binary, root, rows, bytes(bad_q4), weight, x,
                                 output_name="nan-q4.out")
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(output.exists())

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=self.root)

    def tearDown(self):
        self.temp.cleanup()


if __name__ == "__main__":
    unittest.main()
