import unittest
import numpy as np
import mlx.core as mx
from qwen_image21_pose_student import Student, paired_loss
from qwen_image21_pose_optimize import optimize, Weights, teacher_labels


class WeightOptimizationTest(unittest.TestCase):
    def test_line_search_spends_budget_without_leaking_trials(self):
        def fg(x):
            return float(x @ x), 2 * x

        seen = []
        start = np.array([0.001])
        optimize(
            fg, start, "lbfgs", 3, lambda x, record: seen.append((x.copy(), record))
        )
        self.assertEqual(len(seen), 3)
        self.assertEqual(seen[-1][1]["updates"], 0)
        np.testing.assert_array_equal(start, seen[-1][0])
        self.assertEqual(seen[-1][1]["calls"], 3)

    def test_same_first_gradient_and_budget(self):
        for method in ("adamw", "lbfgs"):
            seen = []

            def fg(x):
                seen.append(x.copy())
                diag = np.array([1.0, 4.0])
                return float(x @ (diag * x)), 2 * diag * x

            original = np.array([0.112, -0.152])
            x = optimize(fg, original, method, 5, lambda *args: None)
            self.assertEqual(len(seen), 5)
            np.testing.assert_array_equal(seen[0], original)
            self.assertLess(np.linalg.norm(x), np.linalg.norm(original))

    def test_paired_objective_and_weights_roundtrip(self):
        mx.random.seed(156)
        model = Student(64)
        w = Weights(model)
        vec = w.get()
        x = mx.random.normal((1, 8, 8, 64))
        target = x * 0.9
        index = mx.arange(128 * 128).reshape(1, 128, 128)
        rgb = mx.random.normal((1, 128, 128, 3))
        p, h = model(x, index)
        wt = 1 + 3 * (mx.max(mx.abs(rgb), axis=-1, keepdims=True) > 0.15)
        expected = float(
            mx.mean(mx.square(p - target))
            + 0.75 * mx.mean(wt * mx.square(model.aux(h) - rgb))
        )
        w.set(vec * 0)
        self.assertFalse(w.get().any())
        w.set(vec)
        np.testing.assert_array_equal(w.get(), vec)
        self.assertEqual(float(paired_loss(model, x, target, index, rgb)), expected)

    def test_foreign_teacher_forbidden(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path

        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out / "teacher.jsonl").write_text('{"key":"p072_d0"}\n')
            with self.assertRaises(ValueError):
                teacher_labels(out, out, [dict(key="p000_d0", split="train")], None)
