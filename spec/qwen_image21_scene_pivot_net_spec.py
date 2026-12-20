"""Check source-only localization and the training split boundary."""

from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from qwen_image21_scene_pivot_net import (
    TRAIN_IDS,
    PivotNet,
    frame,
    locate,
    source,
    training_views,
)


def source_view():
    y, x = np.indices((192, 192))
    mask = (x - 95) ** 2 / 18**2 + (y - 96) ** 2 / 9**2 < 1
    return SimpleNamespace(
        palm=np.array([111, 96], np.float32),
        guess=np.array([95, 96], np.float32),
        center=np.array([105, 96]),
        side=1,
        mask=mask,
        features=np.zeros((64, 64, 4), np.float32),
    )


class PivotNetSpec(unittest.TestCase):
    def test_training_rejects_held_out_before_reading(self):
        self.assertEqual(len(TRAIN_IDS), 7)
        with patch.object(Path, "open", side_effect=AssertionError("read")):
            for ids in [("ninja22_018",), ("ninja21_008",), ()]:
                with self.assertRaisesRegex(ValueError, "held-out"):
                    list(training_views(Path("/unused"), ids))

    def test_prediction_ignores_angle_and_annotations(self):
        view = source_view()
        torch.set_num_threads(2)
        model = PivotNet().eval()
        before = locate(model, view)
        view.angle = 123
        view.pivot = object()
        view.ident = "held-out"
        after = locate(model, view)
        np.testing.assert_array_equal(before, after)
        self.assertEqual(after.shape, (2,))
        self.assertEqual(after.dtype, np.float32)
        self.assertTrue(np.isfinite(after).all())

    def test_frame_reflects_arm_and_source_is_finite(self):
        view = source_view()
        np.testing.assert_allclose(frame(view), np.eye(2))
        self.assertEqual(source(view).shape, (7, 48, 48))
        self.assertTrue(np.isfinite(source(view)).all())
        view.side = -1
        view.palm = np.array([79, 96], np.float32)
        np.testing.assert_allclose(frame(view), [[-1, 0], [0, 1]])
        view.palm = view.guess.copy()
        with self.assertRaisesRegex(ValueError, "registration"):
            frame(view)


if __name__ == "__main__":
    unittest.main()
