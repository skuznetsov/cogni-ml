"""Counterexamples for direction fitting, flow convention and spatial indexing."""

import tempfile
import unittest
from pathlib import Path
import numpy as np
from PIL import Image

from scene_fabric_probe import PALETTE, SIGMA, clean_prediction, key, reconstruction, save
from scene_fabric_review import fit, interior


class FabricReviewSpec(unittest.TestCase):
    def test_both_flow_clocks_reach_same_clean_target(self):
        source = np.array([1, -1, 0.4], dtype="<f4")
        noise = np.array([-2, -2, 1.0], dtype="<f4")
        sample = (1 - SIGMA) * source + SIGMA * noise
        qwen = clean_prediction("qwen", sample, noise - source)
        ideo = clean_prediction("ideo", sample, source - noise)
        np.testing.assert_allclose(ideo, source, atol=1e-6)
        np.testing.assert_array_equal(qwen, ideo)
        with self.assertRaises(ValueError):
            clean_prediction("unknown", sample, noise)

    def test_reconstruction_rejects_motion_toward_noise(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            save(root / "stimuli.json", {"hashes": {"photo": "example"}})
            (root / "ideo" / "encode").mkdir(parents=True)
            (root / "ideo" / "trace").mkdir()
            x = np.ones((1024, 128), dtype="<f4")
            (x * 0).tofile(root / "ideo/encode/photo.f32")
            x.tofile(root / "ideo/trace/photo.sample")
            (x * 2).tofile(root / "ideo/trace/photo.clean")
            with self.assertRaisesRegex(ValueError, "flow clock"):
                reconstruction(root, "ideo")
            (x * 0.5).tofile(root / "ideo/trace/photo.clean")
            reconstruction(root, "ideo")

    def test_test_and_source_never_fit_a_direction(self):
        values = {
            key(layout, c, p): np.array([2 * c + p, 3 * p, -1], dtype=float)
            for layout in range(3)
            for c, p in PALETTE
        }
        values["photo"] = values["l2-c0-p0"]
        center, axes, stats = fit(values)
        self.assertEqual(stats["heldout"], [4, 4])
        np.testing.assert_allclose(stats["predictions"]["photo"], [-0.5, -0.5])
        values["photo"] = np.array([1000, -8888, 0])
        for c, p in PALETTE:
            values[key(2, c, p)] = values[key(0, 1 - c, p)]
        new_center, new_axes, new_stats = fit(values)
        np.testing.assert_array_equal(new_center, center)
        np.testing.assert_array_equal(new_axes, axes)
        self.assertEqual(new_stats["heldout"], [0, 4])

    def test_rgb_patch_rows_are_row_major(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "frame.png"
            x = np.zeros((512, 512, 3), dtype=np.uint8)
            x[32:48, 48:64, 0] = 222
            Image.fromarray(x).save(f)
            crop = interior(f, [2 * 32 + 3, 3 * 32 + 2])
            self.assertTrue(np.all(crop[0, ..., 0] == 222))
            self.assertTrue(np.all(crop[1] == 0))
