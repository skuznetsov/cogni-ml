import tempfile
import unittest
from pathlib import Path

import numpy as np

from qwen4_drag_train import load_tap


class DragSpec(unittest.TestCase):
    def test_packed_grid_order_and_finite(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "tap"
            packed = np.zeros((1024, 1152), dtype="<f4")
            packed[:, 0] = np.arange(1024)
            packed.tofile(path)
            grid = load_tap(path).reshape(32, 32, 1152)
            self.assertEqual(grid[1, 0, 0], 2)
            self.assertEqual(grid[0, 2, 0], 4)
            packed[0, 0] = np.nan
            packed.tofile(path)
            with self.assertRaises(ValueError):
                load_tap(path)
            packed[1:].tofile(path)
            with self.assertRaises(ValueError):
                load_tap(path)

    def test_identity_basis_and_cached_directions(self):
        import torch
        from qwen4_drag_field import MotionField, drag_field

        torch.set_num_threads(1)
        torch.manual_seed(22)
        net = MotionField().eval()
        drag = torch.tensor([[[0.0, 0.0], [60.0, -20.0], [-5.0, 12.0]]])
        translated = drag_field(net.translation.expand(-1, -1, -1, 32, 32), drag)
        torch.testing.assert_close(
            translated, drag[..., None, None].expand_as(translated)
        )
        with torch.inference_mode():
            x = torch.randn(1, 28, 32, 32)
            point = torch.tensor([[199.5, 55.5]])
            coeff, _ = net(x, point)
            field = drag_field(coeff, drag)
            self.assertEqual(torch.count_nonzero(field[:, 0]), 0)
            self.assertGreater(torch.count_nonzero(field[:, 1]), 0)
            for j in range(3):
                fresh, _ = net(x, point)
                torch.testing.assert_close(
                    field[:, j : j + 1], drag_field(fresh, drag[:, j : j + 1])
                )
            self.assertEqual(net.grid[0, :, 3, 12].tolist(), point[0].tolist())

    def test_masks_separate_support_from_background_and_mobile(self):
        from qwen4_drag_eval import errors

        obj = np.array([[[1, 1], [0, 0]]], bool)
        anchor = np.array([[[0, 1], [0, 0]]], bool)
        field = np.zeros((1, 1, 2, 2, 2))
        d = dict(
            object_mask=obj,
            anchor_mask=anchor,
            point=np.array([[[7.5, 7.5]]]),
            flow=field.copy(),
        )
        field[0, 0, :, :, 0] = [[3, 7], [0, 4]]
        e = errors(d, field)
        self.assertEqual(
            {k: v.item() for k, v in e.items()},
            dict(mobile=3, anchor=7, background=2, bg_over_1=0.5, click=3),
        )
        field[0, 0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            errors(d, field)

    def test_relative_representation_is_invariant_to_channel_permutation(self):
        from qwen4_drag_train import relative

        x = np.random.default_rng(11).normal(size=(1024, 24)).astype("f")
        a, b = relative(x), relative(x[:, ::-1])
        self.assertEqual(a.shape, (28, 32, 32))
        np.testing.assert_allclose(a, b, atol=1.0e-6)
        self.assertTrue((a[-1, :, :4] == 0).all())
        self.assertTrue((a[-2, :, -4:] == 0).all())

    def test_incompatible_checkpoint_rejected(self):
        import torch
        from qwen4_drag_eval import evaluate

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "project.json").write_text('{"relations":true}')
            torch.save({"representation": "pca-24-test"}, root / "motion.pt")
            with self.assertRaisesRegex(ValueError, "representation"):
                evaluate(root)

    def test_gallery_excludes_fixed_anchor_and_checks_coefficients(self):
        import cv2
        from qwen4_drag_gallery import prepare

        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "image.png"
            self.assertTrue(cv2.imwrite(str(path), np.zeros((512, 512, 3), np.uint8)))
            scalar = np.zeros((32, 32), int)
            obj, anchor = scalar.copy(), scalar.copy()
            obj[0, :2], anchor[0, 1] = 1, 1
            motion = np.zeros((32, 32, 2))
            pred = motion.copy()
            pred[0, :2, 0] = 3, 20
            case = dict(
                id="test",
                category="hinge",
                template="test",
                image=path,
                point=[7.5, 7.5],
                drag=[1, 0],
                flow=motion.tolist(),
                predicted=pred.tolist(),
                object_mask=obj.tolist(),
                anchor_mask=anchor.tolist(),
                coefficients=[motion.tolist()] * 5,
            )
            result = prepare(case)
            self.assertEqual(result["metrics"]["epe"], 3)
            self.assertNotIn(d, result["image"])
            case["coefficients"].pop()
            with self.assertRaises(ValueError):
                prepare(case)
