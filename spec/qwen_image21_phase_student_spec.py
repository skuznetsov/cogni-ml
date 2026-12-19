"""Regressions for one-pass correction, source reuse, and calibration splits."""

import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
import mlx.core as mx
from qwen_image21_phase_bank import schedule
from qwen_image21_phase_student import (
    Student,
    training_data,
    correction_loss,
    prepare,
    move,
    lattice,
    packed,
    physical,
    features,
)
from qwen_image21_phase_refine import support
from qwen_image21_phase_fit import pack
from qwen_image21_phase_distill import distance, reorder


class StudentSpec(unittest.TestCase):
    def test_no_test_records_or_duplicated_identities(self):
        for codec in ("qwen", "ideogram"):
            rows = list(schedule(codec))
            self.assertEqual(len({r["identity"] for r in rows}), 48)
            self.assertEqual(sum(r["split"] == "train" for r in rows), 40)
            self.assertTrue(
                all((r["identity"] >= 72) == (r["split"] == "val") for r in rows)
            )
            for r in rows:
                self.assertTrue((r["dx"] or r["dy"]) % (16 if codec == "qwen" else 8))
                self.assertEqual(r["key"], "c%03d_0" % r["identity"])

    def test_reject_relabelled_pendant_or_changed_source_before_training(self):
        with tempfile.TemporaryDirectory() as tmp:
            bank = Path(tmp)
            row = next(schedule("qwen"))
            (bank / "teacher.log").write_text(json.dumps(row))
            rows = bank / "rows.json"
            rows.write_text(json.dumps([dict(row, key="p01x")]))
            with self.assertRaisesRegex(ValueError, "schedule"):
                training_data(bank, "qwen", None)
            rows.write_text(json.dumps([dict(row, sha256="0" * 64)]))
            source = bank / "z" / "qwen" / (row["key"] + "_a.f32")
            source.parent.mkdir(parents=True)
            source.write_bytes(b"new input")
            with self.assertRaisesRegex(ValueError, "Changed calibration input"):
                training_data(bank, "qwen", None)

    def test_active_loss_penalizes_zero_even_with_one_changed_value(self):
        delta = np.zeros((2, 12, 12, 64), "f")
        delta[:, 5, 4, 11] = 1
        target = mx.array(delta)
        mask = mx.any(target != 0, axis=-1, keepdims=True)
        self.assertAlmostEqual(
            float(correction_loss(mx.zeros_like(target), target, mask)), 1.0
        )
        self.assertAlmostEqual(float(correction_loss(target, target, mask)), 0.0)
        self.assertAlmostEqual(float(correction_loss(-target, target, mask)), 4.0)

    def test_physical_lattice_preserves_geometry_and_affine(self):
        rng = np.random.default_rng(872)
        for c in (64, 128):
            z = rng.standard_normal((12, 12, c)).astype("f")
            aff = (
                np.stack(
                    [np.linspace(-0.2, 0.3, 128), np.linspace(0.5, 1.0, 128)]
                ).astype("f")
                if c == 128
                else np.empty(0)
            )
            v = lattice(z, aff)
            expected = (24, 24, 32) if c == 128 else (12, 12, 64)
            self.assertEqual(v.shape, expected)
            np.testing.assert_allclose(pack(v, aff) if c == 128 else v, z, atol=1e-6)
            q = physical(z)
            np.testing.assert_equal(packed(q), z)
            np.testing.assert_equal(np.asarray(reorder(mx.array(q[None])))[0], z)
            if c == 128:
                np.testing.assert_equal(q[7, 8], z[3, 4, 64:96])
            self.assertEqual(
                Student(v.shape[-1], 48)(
                    mx.array(features(v, v, 3, 0, 8 if c == 128 else 16)[None])
                ).shape,
                (1, *expected),
            )

    def test_rendered_teacher_gradient_and_local_stripes(self):
        target = mx.array(
            np.random.default_rng(93).normal(size=(2, 16, 16, 3)).astype("f")
        )
        good = distance(target, target)
        np.testing.assert_allclose(np.asarray(good), 0, atol=1e-7)
        stripe = mx.array(np.where(np.arange(16) % 2, 1.0, -1.0).astype("f"))[
            None, None, :, None
        ]
        altered = target + stripe
        self.assertTrue(
            bool(mx.all(distance(altered, target) > distance(target + 1, target)))
        )

        def loss(x):
            return mx.mean(distance(x, target))

        value, g = mx.value_and_grad(loss)(altered)
        self.assertLess(float(loss(altered - g)), float(value))

    def test_cached_support_and_one_call_for_signed_moves(self):
        for c in (64, 128):
            src = np.ones((12, 12, c), "f")
            image = np.zeros((1, 192, 192, 3), "f")
            image[:, 50:80, 82:110] = 0.9
            state = prepare(src, lambda _: mx.array(image))
            aff = (
                np.stack([np.zeros(128), np.ones(128)]).astype("f")
                if c == 128
                else np.empty(0)
            )
            stats = (
                np.zeros(32 if c == 128 else 64, "f"),
                np.ones(32 if c == 128 else 64, "f"),
                aff,
            )
            calls = []

            def net(x):
                calls.append(1)
                return mx.ones((*x.shape[:-1], len(stats[0])))

            def parent(z, dx, dy):
                return z, z + 1 if dx or dy else z

            for dx, dy in [(0, -1), (7, 0), (-14, 0), (0, 15), (0, 0), (16, 0), (0, 8)]:
                calls.clear()
                base, output = move(state, dx, dy, parent, net, stats)
                if (dx or dy) % (8 if c == 128 else 16) == 0:
                    self.assertFalse(calls)
                    np.testing.assert_array_equal(output, parent(src, dx, dy)[1])
                else:
                    mask = np.array(support(mx.array(image), dx, dy))[0, ..., 0]
                    self.assertEqual(calls, [1])
                    np.testing.assert_array_equal(base[mask], src[mask] + 1)
                    self.assertTrue(np.any(output[mask] != base[mask]))
                    self.assertEqual(output[~mask].tobytes(), src[~mask].tobytes())
            with self.assertRaises(ValueError):
                move(state, 1, 2, parent, net, stats)


if __name__ == "__main__":
    unittest.main()
