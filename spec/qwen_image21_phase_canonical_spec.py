"""CPU checks for phase tags, matched capacity and absolute source reuse."""

import unittest
import json
from pathlib import Path
import tempfile
import numpy as np
import mlx.core as mx

from qwen_image21_phase_canonical import (
    CanonicalStudent,
    digest,
    load_student,
    move,
    movement_scope,
    parent_hashes,
    prepare,
    signed_phase,
    tags,
)
from qwen_image21_phase_student import active


class CanonicalSpec(unittest.TestCase):
    def test_signed_phase_and_matched_ablation(self):
        for stride in (8, 16):
            self.assertEqual(signed_phase(-stride - 3, stride), -3)
            self.assertEqual(signed_phase(stride + 3, stride), 3)
            a = tags((19.5, 26.5), -3, 2, stride, "phase")
            b = tags((19.5, 26.5), -3, 2, stride, "displacement")
            self.assertEqual(a.shape, (14,))
            self.assertTrue(np.any(a[:8]))
            np.testing.assert_equal(b[:8], 0)
            np.testing.assert_equal(a[8:], b[8:])
            np.testing.assert_allclose(
                a, tags((19.5 + stride, 26.5), -3, 2, stride, "phase"), atol=3e-6
            )

    def test_absolute_source_and_diagonal(self):
        with mx.stream(mx.cpu):
            src = np.ones((12, 12, 64), "f")
            image = np.zeros((1, 192, 192, 3), "f")
            image[:, 50:80, 82:110] = 0.9
            state = prepare(src, lambda _: mx.array(image))
            stats = (np.zeros(64, "f"), np.ones(64, "f"), np.empty(0))
            calls = []

            def parent(z, dx, dy):
                calls.append((dx, dy))
                return z, z + 1

            def net(x):
                return mx.zeros((*x.shape[:-1], 64))

            first = move(state, 3, -2, parent, net, stats, "phase")
            second = move(state, 3, -2, parent, net, stats, "phase")
            np.testing.assert_equal(first, second)
            np.testing.assert_equal(state.z, src)
            np.testing.assert_equal(move(state, 0, 0, parent, net, stats, "phase"), src)
            self.assertEqual(calls, [(3, 0), (0, -2)] * 2)
            self.assertFalse(state.z.flags.writeable)
            with self.assertRaises(ValueError):
                move(state, 192, 0, parent, net, stats, "phase")

    def test_network_shape_and_zero_initialization(self):
        with mx.stream(mx.cpu):
            for channels, shape in ((64, (12, 12)), (32, (24, 24))):
                net = CanonicalStudent(channels, width=16)
                result = np.asarray(net(mx.zeros((1, *shape, 5 * channels + 8 + 14))))
                self.assertEqual(result.shape, (1, *shape, channels))
                np.testing.assert_equal(result, 0)

    def test_centered_phase_has_same_periodic_features(self):
        for stride in (8, 16):
            for dx in range(-31, 32):
                centered = (dx + stride // 2) % stride - stride // 2
                a = tags((13.25, 32.5), dx, 0, stride, "phase")
                b = tags((13.25, 32.5), centered, 0, stride, "phase")
                # Absolute periodic coordinates and displacement harmonics agree.
                np.testing.assert_allclose(a[:8], b[:8], atol=5e-6)
                np.testing.assert_allclose(a[10:], b[10:], atol=5e-6)

    def test_inactive_and_zero_bytes_and_extrapolation(self):
        with mx.stream(mx.cpu):
            src = np.random.default_rng(42).normal(size=(12, 12, 64)).astype("f")
            image = np.zeros((1, 192, 192, 3), "f")
            image[:, 70:76, 70:76] = 1
            state = prepare(src, lambda _: mx.array(image))
            stats = (np.zeros(64, "f"), np.ones(64, "f"), np.empty(0))

            def parent(z, dx, dy):
                return (z, z + 1)

            def net(x):
                return mx.ones((*x.shape[:-1], 64))

            self.assertEqual(
                move(state, 0, 0, parent, net, stats, "phase").tobytes(), src.tobytes()
            )
            result = move(state, -3, 0, parent, net, stats, "phase")
            mask = active(state, -3, 0)
            self.assertEqual(result[~mask].tobytes(), src[~mask].tobytes())
            with self.assertWarns(RuntimeWarning):
                move(state, 19, 0, parent, net, stats, "phase")
            self.assertEqual(movement_scope(19, 0), "out-of-distribution")

    def test_stale_parent_and_mixed_weights_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            parent = root / "parent"
            p = parent / "qwen"
            p.mkdir(parents=True)
            for name in ("norm.npz", "x.safetensors", "y.safetensors"):
                (p / name).write_bytes(name.encode())
            dest = root / "dest"
            out = dest / "qwen" / "phase"
            out.mkdir(parents=True)
            weights = out / "student.safetensors"
            weights.write_bytes(b"phase")
            info = dict(
                codec="qwen",
                variant="phase",
                parent=parent_hashes(parent, "qwen"),
                sha256=digest(weights),
            )
            (out / "fit.json").write_text(json.dumps(info))
            weights.write_bytes(b"other variant")
            with self.assertRaisesRegex(ValueError, "mismatch"):
                load_student(parent, dest, "qwen", "phase")
            weights.write_bytes(b"phase")
            (p / "x.safetensors").write_bytes(b"new parent")
            with self.assertRaisesRegex(ValueError, "mismatch"):
                load_student(parent, dest, "qwen", "phase")


class PoseSupportSpec(unittest.TestCase):
    def test_corner_and_stride_never_leak_outside_the_final_support(self):
        src = np.zeros((12, 12, 64), "f")
        im = np.zeros((1, 192, 192, 3), "f")
        im[:, 61:65, 61:65] = 1
        state = prepare(src, lambda _: mx.array(im))
        stats = (np.zeros(64, "f"), np.ones(64, "f"), np.empty(0))

        def parent(z, dx, dy):
            return z, z + 1

        def net(x):
            return mx.ones((*x.shape[:-1], 64))

        for dx, dy in [(16, 0), (50, 50)]:
            with self.assertWarns(RuntimeWarning):
                out = move(state, dx, dy, parent, net, stats, "phase")
            mask = active(state, dx, dy)
            self.assertEqual(out[~mask].tobytes(), src[~mask].tobytes())
            self.assertTrue(out[mask].any())
        self.assertFalse(state.x.flags.writeable or state.y.flags.writeable)


if __name__ == "__main__":
    unittest.main()
