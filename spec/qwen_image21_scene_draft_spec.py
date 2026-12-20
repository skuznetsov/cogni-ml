"""Guard the boundary between known synthetic poses and the preview network."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from qwen_image21_scene_draft import LOCAL, TEST, TRAIN, View, inverse_flow, poses
from qwen_image21_scene_draft_preview import calibration, inputs
from qwen_image21_scene_draft_train import (
    LAYERS,
    Draft,
    fit,
    load_teacher,
    predict,
    samples,
    shuffle_order,
)


class WristDraftSpec(unittest.TestCase):
    def test_training_and_two_holdouts_are_disjoint(self):
        rows, near = list(poses()), list(poses(True))
        train = [r for r in rows if r["split"] == "train"]
        test = inputs(rows)
        self.assertEqual([len(train), len(test), len(near)], [42, 48, 20])
        self.assertEqual(len({r["id"] for r in rows + near}), 7 + 12 + 5)
        self.assertTrue(set(TRAIN).isdisjoint(TEST))
        self.assertEqual({r["angle"] for r in train}, set(TRAIN))
        self.assertEqual({r["angle"] for r in test + near}, set(TEST))
        self.assertTrue(all(r["id"].startswith("ninja22_") for r in test))
        with self.assertRaisesRegex(ValueError, "held-out"):
            samples(Path("/unused"), near)
        poisoned = [{**r, "pivot": None} if r["split"] == "test" else r for r in rows]
        self.assertEqual(inputs(poisoned), test)
        np.testing.assert_array_equal(calibration(poisoned), calibration(rows))
        self.assertNotIn("pivot", test[0])

    def test_capture_identity_and_missing_layer_signal(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            meta = dict(
                shape=[16, 16, 64],
                dtype="float32-le",
                layout="HWC",
                sigma=0.35,
                layers=[{"layer": i} for i in LAYERS],
            )
            for key in ("identity", "pose"):
                meta["duplicate"] = key == "identity"
                (root / f"{key}.json").write_text(json.dumps(meta))
                for i in LAYERS:
                    np.full((16, 16, 64), float(key == "pose"), dtype="<f4").tofile(
                        root / f"{key}.layer{i}.f32"
                    )
                self.assertEqual(tuple(load_teacher(root, key).shape), (256, 16, 16))
                np.full((16, 16, 64), float(key != "pose"), dtype="<f4").tofile(
                    root / f"{key}.layer15.f32"
                )
                with self.assertRaisesRegex(ValueError, "invalid teacher"):
                    load_teacher(root, key)

    def test_shuffle_breaks_only_command_association(self):
        order = shuffle_order(42).tolist()
        self.assertEqual(sorted(order), list(range(42)))
        for i, j in enumerate(order):
            self.assertNotEqual(i, j)
            self.assertEqual(i // len(TRAIN), j // len(TRAIN))

    def test_mirrored_command_and_exact_zero(self):
        mirror = np.array([-1, 1], np.float32)
        np.testing.assert_allclose(
            inverse_flow(LOCAL, 34, 1) * mirror, inverse_flow(LOCAL * mirror, -34, -1)
        )
        model = Draft(training_head=False).eval()
        for side in (-1, 1):
            view = SimpleNamespace(
                side=side,
                grid=LOCAL,
                guess=np.zeros(2, np.float32),
                palm=np.array([10 * side, 0], np.float32),
                mask=np.ones((64, 64), bool),
                features=np.ones((64, 64, 4), np.float32),
            )
            view.y, view.x = np.indices((64, 64))
            view.field = lambda angle: View.field(view, angle)
            result, _ = predict(model, view, 0)
            np.testing.assert_array_equal(result, np.zeros_like(result))

    def test_teacher_changes_flow_training_but_is_absent_at_inference(self):
        rng = torch.Generator().manual_seed(57)
        x = torch.randn(6, 13, 32, 32, generator=rng)
        data = (
            x,
            torch.ones(6, 2, 64, 64),
            torch.randn(6, 2, 64, 64, generator=rng),
            torch.ones(6, 1, 64, 64),
        )
        y = torch.randn(6, 256, 16, 16, generator=rng)
        plain, a = fit(data, None, "plain", 1729, steps=3)
        ffn, b = fit(data, y, "ffn", 1729, steps=3)
        self.assertEqual(a[0]["flow"], b[0]["flow"])
        self.assertGreater(b[0]["aux"], 0)
        self.assertGreater(b[-1]["full_train_aux_mse"], 0)
        self.assertAlmostEqual(b[-1]["zero_aux_mse"], y.square().mean().item())
        self.assertFalse(torch.equal(plain["fine.0.weight"], ffn["fine.0.weight"]))
        model = Draft(training_head=False)
        model.load_state_dict(ffn, strict=True)
        output, aux = model(x)
        self.assertIsNone(aux)
        self.assertTrue(torch.isfinite(output).all())
        self.assertLessEqual(output.abs().max().item(), 1.0)


if __name__ == "__main__":
    unittest.main()
