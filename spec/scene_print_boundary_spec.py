"""CPU checks for boundary metrics and pixelwise readout."""

import unittest

import numpy as np

import scene_print_boundary as boundary


class BoundarySpec(unittest.TestCase):
    def test_metrics_and_leakage(self):
        y = np.zeros((512, 512), np.uint8)
        y[20:100, 20:100] = 1
        y[30:40, 30:40] = 2
        y[150:180, 200:230] = 3
        exact = boundary.measure(y, y)
        self.assertEqual(exact["metrics"]["dress"]["iou"], 1)
        self.assertEqual(exact["metrics"]["bag"]["boundary_f1"], 1)
        pred = y.copy()
        pred[pred == 2] = 1
        pred[pred == 3] = 1
        report = boundary.measure(y, pred)
        self.assertEqual(report["dots_to_garment"], 100)
        self.assertEqual(report["bag_to_garment"], 900)

    def test_click_excludes_detached_swatch(self):
        pred = np.zeros((512, 512), np.uint8)
        pred[150:170, 245:265] = 1
        pred[155:160, 250:255] = 2
        pred[300:310, 300:310] = 1
        selected = boundary.clicked_dress(pred)
        self.assertEqual(selected.sum(), 400)
        self.assertFalse(selected[305, 305])

    def test_readout_uses_only_pixel_values(self):
        rng = np.random.default_rng(43)
        y = rng.integers(0, 4, size=(512, 512), dtype=np.uint8)
        x = np.eye(4, dtype=np.float32)[y] + rng.normal(0, 0.03, (512, 512, 4))
        model = boundary.fit([(x, y)])
        self.assertGreater(np.mean(boundary.predict(model, x) == y), 0.999)
        with self.assertRaises(ValueError):
            boundary.labels(y == 1, y == 2, y == 3)


if __name__ == "__main__":
    unittest.main()
