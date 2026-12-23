"""CPU checks for calibration, transfer and the false density improvement."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image

from scene_dot_probe import cells
from scene_dot_transfer import pixels
from scene_dot_transfer import fit_map, occupancy, predict, projection, relative_gain, spatial_score


class DotTransferSpec(unittest.TestCase):
    def test_fit_and_masked_shuffle(self):
        rng = np.random.default_rng(54)
        x = rng.normal(size=(500, 8))
        model = fit_map(x, x + 0.75 * x + 0.25)
        src = rng.normal(size=(6, 8)).astype("<f4")
        src[5, 0] = -0.0
        coverage = np.array([1, 1, 1, 0.5, 0, 0])[:, None]
        result = predict(src, coverage, model, np.ones(8), np.arange(7, -1, -1))
        local = result["local"] - src
        np.testing.assert_allclose(local, (0.75 * src + 0.25) * coverage, atol=0.005)
        np.testing.assert_allclose(local[:, ::-1], result["shuffle"] - src, atol=1e-6)
        for x in result.values():
            self.assertEqual(x[4:].tobytes(), src[4:].tobytes())
        with self.assertRaises(ValueError):
            predict(src, coverage, model, np.ones(8), np.zeros(8, dtype=int))
        with self.assertRaises(ValueError):
            fit_map(np.ones_like(src), src)

    def test_spatial_registration(self):
        mask = np.zeros((512, 512), bool)
        mask[16:24, 32:48] = True
        self.assertEqual(occupancy(mask)[34, 0], 0.5)
        self.assertEqual(cells(mask, [34]).sum(), 128)
        self.assertEqual(cells(mask, [65]).sum(), 0)

    def test_scoring_uses_three_channels_for_both_decoders(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "input.png"
            Image.new("RGBA", (2, 3), (30, 40, 50, 17)).save(path)
            result = pixels(path)
            self.assertEqual(result.shape, (3, 2, 3))
            self.assertEqual(result.mean(), 40.0)

    def test_joint_projection(self):
        a = np.eye(4) + 0.2
        factors = np.array([1, -1, 0.1, 0.6])
        np.testing.assert_allclose(projection(a, factors @ a), factors)
        with self.assertRaises(ValueError):
            projection(np.ones((4, 4)), np.ones(4))
        with self.assertRaises(ValueError):
            relative_gain(a, a, a)

    def test_suppressing_all_dots_can_lower_error(self):
        before = np.array([[True, True, False, False]])
        after = np.array([[False, False, True, False]])
        blank = np.zeros((1, 4, 3))
        gain = relative_gain(blank, before[..., None] * 255 + blank, after[..., None] * 255 + blank)
        self.assertGreater(gain, 0)
        score = spatial_score(blank, before, after, np.ones_like(after))
        self.assertEqual(score["new"]["white"], 0)
        self.assertEqual(score["removed"]["white"], 0)
