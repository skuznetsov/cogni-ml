"""Controls for the multi-view Yale teacher and one-view student."""
from pathlib import Path
import sys
import unittest

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from qwen_image21_apply_yale_relight import portrait
from qwen_image21_yale_relight import TARGETS, CanonicalRelight, coordinates
from qwen_image21_yale_distill import (
    distill_loss, light_basis, light_penalty, make_student, material, renderer_digest,
)
from qwen_image21_yale_teacher import Teacher, held_predictions, spatial_weight, teacher_schedule


class TeacherSpec(unittest.TestCase):
    def test_matching_frozen_renderer_and_trainable_encoder(self):
        from mlx.utils import tree_flatten
        teacher = Teacher(4, width=12, depth=1)
        student = make_student(teacher, 4, width=12, depth=1)
        self.assertEqual(renderer_digest(teacher), renderer_digest(student))
        keys = {k.split(".")[0] for k, _ in tree_flatten(student.trainable_parameters())}
        self.assertEqual(keys, {"stem", "body", "code", "direction"})
        code = mx.random.normal((2, 12, 12, 4))
        request = mx.array([[0.1, 0.2], [-0.1, 0.2]])
        np.testing.assert_array_equal(np.asarray(teacher.render(code, request)),
                                      np.asarray(student.render(code, request)))

    def test_optimizer_changes_encoder_and_preserves_renderer(self):
        mx.random.seed(8461)
        teacher = Teacher(4, width=12, depth=1)
        student = make_student(teacher, 4, width=12, depth=1)
        before = renderer_digest(teacher)
        initial = np.asarray(student.code.weight).copy()
        x = mx.random.normal((30, 12, 12, 4))
        lights = mx.random.normal((30, 2))
        code = teacher.encode(x[None], lights)[0]
        features = material(teacher, code[None])[0]
        output = teacher.render(mx.broadcast_to(code, x.shape), lights)
        grad = nn.value_and_grad(student, distill_loss)
        loss, grads = grad(student, x, lights, mx.arange(30)[::-1], spatial_weight(),
                           light_basis(lights), code, features, output)
        optim.AdamW(learning_rate=0.001).update(student, grads)
        self.assertTrue(np.isfinite(loss.item()))
        self.assertFalse(np.array_equal(initial, np.asarray(student.code.weight)))
        self.assertEqual(renderer_digest(student), before)
        self.assertEqual(renderer_digest(teacher), before)

    def test_held_only_loader_rejects_wrong_training_roster(self):
        import json
        from tempfile import TemporaryDirectory
        from qwen_image21_yale_relight import SPLITS, hashes
        from qwen_image21_yale_teacher import load_teacher

        with TemporaryDirectory() as d:
            out = Path(d)
            for name in ("net.safetensors", "stats.npz"):
                (out / name).touch()
            meta = dict(codec="qwen", architecture="set_teacher", angles=[[0, 0]],
                        hashes=hashes(out), digests={"a" * 64: "held-out"},
                        train=sorted(SPLITS["train"]), val=sorted(SPLITS["val"]))
            (out / "selection.json").write_text(json.dumps(meta))
            with self.assertRaisesRegex(ValueError, "roster"):
                load_teacher(out, "qwen", [(0, 0)], expected_keys={"train-only"})

    def test_light_penalty_for_constant_code_and_quadratic_leakage(self):
        labels = np.random.default_rng(8461).normal(size=(30, 2))
        basis = light_basis(labels)
        code = mx.ones((30, 2, 2, 4))
        weight = mx.ones((1, 2, 2, 1))
        self.assertLess(light_penalty(code, basis, weight).item(), 1e-9)
        leaked = code * mx.array(labels[:, 0, None, None, None] ** 2)
        self.assertGreater(light_penalty(leaked, basis, weight).item(), 0.1)

    def test_full_frame_ablation_has_no_face_window(self):
        from tempfile import TemporaryDirectory
        model = CanonicalRelight(4, width=12, depth=1, readout="delta")
        z = np.random.default_rng(2).normal(size=(32, 32, 4)).astype(np.float32)
        stats = dict(mean=np.zeros(4, np.float32), std=np.ones(4, np.float32))
        with TemporaryDirectory() as d:
            out = Path(d)
            portrait(model, stats, z, out)
            path = out / "girl-z/reverse.f32"
            local = np.fromfile(path, "<f4").reshape(z.shape)
            np.testing.assert_array_equal(local[:10], z[:10])
            info = portrait(model, stats, z, out, whole_frame=True)
            full = np.fromfile(path, "<f4").reshape(z.shape)
            self.assertEqual(info["roi_xyxy_tokens"], [0, 0, 32, 32])
            self.assertTrue(np.all(np.any(full != z, axis=-1)))
            self.assertEqual(np.asarray(coordinates(32, 32)).shape, (1, 32, 32, 2))
            y, x = np.mgrid[:12, :12].astype(np.float32)
            grid = np.stack([(x - 5.5) / 6, (y - 5.5) / 6], axis=-1)
            np.testing.assert_array_equal(np.asarray(coordinates())[0], grid)

    def test_alternating_view_coverage(self):
        schedule = teacher_schedule(8461, 2, 3)
        self.assertEqual(len(schedule), 6)
        for chunk in schedule.reshape(2, 3, -1):
            self.assertEqual(sorted(chunk[:, 0]), [0, 1, 2])
        for n, row in enumerate(schedule):
            indices = row[1:][row[1:] >= 0]
            self.assertEqual(len(set(indices)), 30 if n < 3 else 24)
            self.assertLess(max(indices), 30)

    def test_joint_view_permutation_does_not_change_code(self):
        net = Teacher(4, width=12, depth=1)
        z, lights = mx.random.normal((2, 30, 12, 12, 4)), mx.random.normal((30, 2))
        before = net.encode(z, lights)
        after = net.encode(z[:, ::-1], lights[::-1])
        np.testing.assert_allclose(np.asarray(before), np.asarray(after), atol=1e-6)

    def test_teacher_predictions_cannot_read_any_evaluated_view(self):
        angles = list(TARGETS) + [(i, 12) for i in range(24)]
        z = np.random.default_rng(0).normal(size=(2, 30, 12, 12, 4)).astype(np.float32)
        net = Teacher(4, width=12, depth=1)
        first = held_predictions(net, z, angles)
        self.assertEqual(first.shape, (12, 12, 12, 4))
        z[:, :6] = 900
        np.testing.assert_array_equal(first, held_predictions(net, z, angles))
        z[:, 6] += 1
        self.assertFalse(np.array_equal(first, held_predictions(net, z, angles)))


if __name__ == "__main__":
    unittest.main()
