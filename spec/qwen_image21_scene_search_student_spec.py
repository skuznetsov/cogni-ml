"""Guards for the teacher/student split, exported network and hit parity."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from qwen_image21_scene_search import PARTS, fixtures, targets
from qwen_image21_scene_search_student import (
    check_points,
    export,
    forward,
    label,
    model_and_aux,
    read_arrays,
    teacher_features,
    train_one,
    validate_training,
    variants,
)


class SceneStudentSpec(unittest.TestCase):
    def test_transform_order_and_training_split(self):
        subjects, train, test = fixtures()
        records = list(variants(train))
        self.assertEqual(len({r["id"] for r in records}), 70)
        self.assertEqual({r["source"] for r in records}, set(train))
        self.assertTrue(all(i.startswith("ninja21_") for i in train))
        self.assertFalse(set(train).intersection(test))
        self.assertEqual([r["source"] for r in records[:7]], train)
        for r in records:
            ref = targets(subjects[r["source"]], False)
            got = label(subjects[r["source"]], r)
            for p in PARTS:
                for (x, y), (u, v) in zip(ref[p], got[p], strict=True):
                    self.assertEqual(191 - u if r["mirror"] else u, x + r["dx"] * 0.75)
                    self.assertEqual(v, y + r["dy"] * 0.75)
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            records[0]["source"] = test[0]
            for r in records:
                name = r["id"].removesuffix("_flip") + ".png"
                r["pose"] = str((root / "augmented" / name).resolve())
            (root / "training.json").write_text(json.dumps(records))
            with self.assertRaisesRegex(ValueError, "wrong source"):
                validate_training(root, root, train)

    def test_pca_cannot_fit_other_views(self):
        q = np.random.default_rng(8).normal(size=(3, 20, 16)).astype("f")
        a = teacher_features(q, 2, 5)
        np.testing.assert_allclose(a[:2].reshape(-1, 5).std(0), 1, atol=2e-6)
        q[2] *= 1e3
        b = teacher_features(q, 2, 5)
        np.testing.assert_array_equal(a[:2], b[:2])
        self.assertFalse(np.allclose(a[2], b[2]))
        with self.assertRaises(ValueError):
            teacher_features(np.zeros_like(q), 2, 5)

    def test_native_hit_near_threshold_cannot_change(self):
        ref = np.array([[[12.0, 0.0]] * 4])
        rows = [{"targets": {p: [[0, 0]] for p in PARTS}}]
        self.assertEqual(check_points(ref, ref, rows), 0)
        with self.assertRaisesRegex(ValueError, "hit changed"):
            check_points(ref + 1e-5, ref, rows)
        with self.assertRaisesRegex(ValueError, "coordinate mismatch"):
            check_points(ref + 1, ref, rows)

    def test_corrupt_captures(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for a in [np.zeros(255, "f"), np.full(256, np.nan, "f")]:
                a.tofile(root / "one.f32")
                with self.assertRaises(ValueError):
                    read_arrays(root, ["one"], ".f32", 1)

    def test_labels_control_ignores_both_teacher_targets_and_export_drops_aux(self):
        import torch

        torch.manual_seed(2)
        z = torch.randn(3, 256, 64)
        y = torch.randn(3, 4, 256)
        aux = torch.randn(3, 256, 32)
        a = train_one(3, "labels", z, y, y, aux, 3, steps=2)
        b = train_one(3, "labels", z, y, -y, -aux, 3, steps=2)
        for first, second in zip(a.parameters(), b.parameters(), strict=True):
            self.assertTrue(torch.equal(first, second))
        model, _ = model_and_aux()
        out, _ = forward(model, z)
        self.assertEqual(tuple(out.shape), (3, 4, 256))
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "test.q3s"
            export(model, path)
            self.assertEqual(path.stat().st_size, 4 + 20708 * 4)
            self.assertEqual(path.read_bytes()[:4], b"Q3S1")
