"""Controls for frozen, source-only motion fields and their evaluation."""

import copy
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from qwen4_drag_field import MotionField, drag_field
from scene_photo_cases import CROPS, PAIRS, case_rows
from scene_photo_probe import (
    checkpoint,
    evaluate,
    flow,
    map_gesture,
    predict,
    scalar_bound,
    translate,
)


class PhotoProbeTest(unittest.TestCase):
    def test_tracks_and_grips(self):
        cases = list(case_rows())
        self.assertEqual(8, len(cases))
        self.assertEqual(7, len(PAIRS))
        self.assertEqual(11, len(CROPS))
        self.assertEqual(48, sum(scalar_bound(c)["count"] for c in cases))
        for c in cases:
            self.assertNotEqual(c["source"], c["after"])
            self.assertNotIn(c["grip"], [p["xy"] for p in c["points"]])
            self.assertTrue(all(0 <= v < 512 for p in c["points"] for v in p["xy"] + p["end"]))
            full = evaluate(translate(1), c)
            still = evaluate(translate(0), c)
            self.assertEqual(0, full["grip_error"])
            self.assertEqual(0, still["fixed"])
            self.assertAlmostEqual(still["grip_error"], full["fixed"])
            self.assertLessEqual(
                scalar_bound(c)["mobile"], min(full["mobile"], still["mobile"]) + 1e-9
            )

    def test_impossible_displacements(self):
        row = {
            "drag": [4, 0],
            "points": [
                dict(xy=[8, 8], end=p, role="mobile") for p in ([10, 8], [6, 8], [14, 8], [10, 12])
            ],
        }
        bound = scalar_bound(row)
        self.assertEqual(1, bound["opposite"])
        self.assertEqual(1, bound["beyond"])
        self.assertEqual(2, bound["mobile"])
        row["drag"] = [0, 0]
        self.assertTrue(np.isfinite(scalar_bound(row)["mobile"]))

    def test_click_only_and_vector_order(self):
        torch.set_num_threads(1)
        data = np.random.default_rng(14)
        x = {
            k: data.normal(size=(1024, c)).astype("f")
            for k, c in [("qwen", 64), ("ideo", 128), ("vision", 24)]
        }
        net = MotionField().eval()
        case = next(case_rows())
        grip = case["grip"]
        field = predict(net, x, grip)
        other = copy.deepcopy(case)
        other["points"][0]["end"] = [0, 0]
        other["drag"] = [27, -52]
        again = predict(net, x, other["grip"])
        for name, coeff in field.items():
            np.testing.assert_array_equal(again[name], coeff)
            self.assertTrue(np.all(flow(coeff, [0, 0]) == 0))
            if name not in ("Vision drag", "Vision linear", "Stationary"):
                self.assertAlmostEqual(0, evaluate(coeff, case)["grip_error"], places=5)
            self.assertTrue(np.isfinite(coeff).all())
        learned = field["Vision drag"]
        ref = drag_field(
            torch.from_numpy(learned)[None],
            torch.tensor([[other["drag"]]], dtype=torch.float32),
        )
        np.testing.assert_allclose(
            flow(learned, other["drag"]), ref[0, 0].permute(1, 2, 0).numpy(), atol=3e-5
        )
        self.assertNotEqual(evaluate(learned, case)["mobile"], evaluate(learned, other)["mobile"])

    def test_exclusion_and_anchors(self):
        case = next(case_rows())
        case["points"][-1]["end"][0] += 1
        with self.assertRaisesRegex(ValueError, "stationary"):
            evaluate(translate(0), case)
        case["points"][0]["xy"] = case["grip"]
        with self.assertRaisesRegex(ValueError, "Grip"):
            evaluate(translate(1), case)

    def test_incompatible_features(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "head.pt"
            torch.save(dict(representation="pca-24"), p)
            with self.assertRaisesRegex(ValueError, "Incompatible"):
                checkpoint(p)

    def test_full_photo_fit(self):
        design = {"size": [1024, 512], "fit": [0, 128, 512, 256]}
        self.assertEqual(([250, 178], [25, -10]), map_gesture(design, [500, 100, 50, -20]))
        self.assertEqual(([511, 383], [0, 0]), map_gesture(design, [1023, 511, 0, 0]))
        for gesture in [[-1, 0, 1, 1], [0, 0, 1024, 0], [100, 500, 0, 12]]:
            with self.assertRaisesRegex(ValueError, "outside"):
                map_gesture(design, gesture)


if __name__ == "__main__":
    unittest.main()
