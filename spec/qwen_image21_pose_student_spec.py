"""Check the geometry independently with exact integer landmarks."""

import unittest
from pathlib import Path
import tempfile
import json

import mlx.core as mx
import numpy as np
from qwen_image21_pose_student import (
    batch_route,
    checked_rows,
    crop,
    field_indices,
    fold,
    unfold,
    predict,
    Student,
)


def pair():
    return dict(
        key="p072_d3",
        source="p072",
        split="test",
        identity=72,
        rotation=90,
        a={"x": 78, "y": 91, "z": 70},
        b={"x": 89, "y": 102, "z": 70},
        dx=11,
        dy=11,
    )


class PoseSpec(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        mx.set_default_device(mx.cpu)

    def test_rotate_and_shift_index(self):
        # Independent forward map of pixel centers and an out-of-bounds check.
        x = np.zeros((2, 128, 128, 1), dtype="f")
        for i in range(2):
            x[i, 50, 74] = i + 1
        idx = [field_indices((63, 61), (69, 63), d) for d in (0, 90)]
        moved = np.asarray(batch_route(mx.array(x), mx.array(np.stack(idx))))
        self.assertEqual(moved[0, 52, 80, 0], 1)
        self.assertEqual(moved[1, 74, 79, 0], 2)
        self.assertEqual(moved.sum(), 3)
        x[:] = 1
        moved = np.asarray(batch_route(mx.array(x), mx.array(np.stack(idx))))
        self.assertEqual(moved[0, :, :6].sum(), 0)
        self.assertEqual(moved.max(), 1)

    def test_four_turns_and_shuffle(self):
        x = mx.arange(128 * 128).reshape(1, 128, 128, 1)
        np.testing.assert_array_equal(np.asarray(unfold(fold(x, 4), 4)), np.asarray(x))
        y = x
        for _ in range(4):
            y = batch_route(y, mx.array(field_indices((64, 64), (64, 64), 90)[None]))
        np.testing.assert_array_equal(np.asarray(x), np.asarray(y))

    def test_support_and_immutable_source(self):
        r = pair()
        for channels in (32, 64):
            c = 128 if channels == 32 else 64
            z = np.random.default_rng(17).normal(size=(12, 12, c)).astype("f")
            z[0, 0, 0] = -0.0
            initial = z.tobytes()
            net = Student(channels)
            stats = (
                np.zeros(channels, dtype="f"),
                np.ones(channels, dtype="f"),
                np.stack([np.zeros(c, dtype="f"), np.ones(c, dtype="f")])
                if c == 128
                else np.empty(0, dtype="f"),
            )
            result = predict(z, r, net, stats)
            self.assertTrue(np.isfinite(result).all())
            self.assertEqual(z.tobytes(), initial)
            y, x = crop(r["b"])
            m = np.ones((12, 12), bool)
            m[y : y + 8, x : x + 8] = False
            self.assertEqual(result[m].tobytes(), z[m].tobytes())
            self.assertEqual(
                predict(
                    z, dict(r, b=r["a"], dx=0, dy=0, rotation=0), net, stats
                ).tobytes(),
                initial,
            )

    def test_bad_rows(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            rows = [
                dict(pair(), identity=i, source=f"p{i:03}", key=f"p{i:03}_d{j}")
                for i in range(72, 80)
                for j in range(4)
            ]

            def check(table):
                (root / "rows.json").write_text(json.dumps(table))
                return checked_rows(root, True)

            self.assertEqual(check(rows), rows)
            for wrong in (
                dict(dx=8),
                dict(rotation=180),
                dict(key="../x"),
                dict(split="train"),
                dict(identity=0),
                dict(source="p071"),
                dict(key=rows[1]["key"]),
            ):
                with self.assertRaises(ValueError):
                    check([dict(rows[0], **wrong), *rows[1:]])
            with self.assertRaises(ValueError):
                check(rows[:-1])

    def test_reject_unmatched_weights_before_deserialization(self):
        from qwen_image21_pose_student import load
        from qwen_image21_phase_student import digest

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            weights = root / "student.safetensors"
            weights.write_bytes(b"original")
            norm = root / "norm.npz"
            norm.write_bytes(b"stats")
            (root / "fit.json").write_text(
                json.dumps(
                    dict(codec="qwen", sha256=digest(weights), norm_sha256=digest(norm))
                )
            )
            with self.assertRaisesRegex(ValueError, "checkpoint mismatch"):
                load(root, "ideogram")
            weights.write_bytes(b"replaced")
            with self.assertRaisesRegex(ValueError, "checkpoint mismatch"):
                load(root, "qwen")
            weights.write_bytes(b"original")
            norm.write_bytes(b"replaced")
            with self.assertRaisesRegex(ValueError, "checkpoint mismatch"):
                load(root, "qwen")

    def test_training_insertion_matches_replay_for_both_packings(self):
        from qwen_image21_pose_student import patch
        from qwen_image21_pose_tune import place
        from qwen_image21_pose_replay import protected

        def copy_patch(x, indices):
            return x, None

        rng = np.random.default_rng(51)
        for n, packed in [(64, 64), (32, 128)]:
            z = rng.normal(size=(12, 12, packed)).astype("f")
            aff = np.empty(0, dtype="f")
            if packed == 128:
                lo = rng.normal(size=128).astype("f")
                aff = np.stack([lo, lo + rng.uniform(0.1, 3, size=128).astype("f")])
            stats = (
                rng.normal(size=n).astype("f"),
                rng.uniform(0.25, 3, size=n).astype("f"),
                aff,
            )
            for x, y in [(48, 48), (89, 102), (144, 144)]:
                r = dict(
                    pair(),
                    a=dict(x=x + 1 if x < 144 else x - 1, y=y, z=70),
                    b=dict(x=x, y=y, z=70),
                    dx=-1 if x < 144 else 1,
                    dy=0,
                )
                expected = predict(z, r, copy_patch, stats)
                observed = place(
                    mx.array(patch(z, r["a"], stats)[None]),
                    mx.array(z[None]),
                    *crop(r["b"]),
                    tuple(map(mx.array, stats)),
                )
                actual = np.asarray(observed)[0]
                protected(z, actual, r["b"])
                np.testing.assert_allclose(actual, expected, atol=2e-6, rtol=1e-6)

    def test_protected_and_deterministic_guards(self):
        from qwen_image21_pose_replay import benchmark, protected

        a = np.zeros((12, 12, 64), dtype="f")
        b = a.copy()
        b[0, 0, 0] = -0.0
        with self.assertRaisesRegex(ValueError, "Protected tokens"):
            protected(a, b, pair()["b"])
        rows = iter([a, b])
        with self.assertRaisesRegex(ValueError, "Nondeterministic"):
            benchmark(lambda: next(rows), 1)
        with self.assertRaisesRegex(ValueError, "Nonfinite"):
            benchmark(lambda: np.array([np.nan]), 1)

    def test_signed_response_distinguishes_inversion_and_orthogonal_noise(self):
        from qwen_image21_pose_report import response

        reference = np.array([1.0, -1.0])
        self.assertEqual(response(-reference, reference), -1)
        self.assertEqual(response([1, 1], reference), 0)
        self.assertAlmostEqual(response(0.2j, 1j), 0.2)
        with self.assertRaises(ValueError):
            response(reference, reference * 0)
