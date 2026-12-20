"""Falsifiers for the shared pose and independent render checks."""

import unittest
import numpy as np
import qwen_image21_scene_bend_depth as study


class BendDepthSpec(unittest.TestCase):
    def test_registered_pose_and_pins(self):
        rigs = study.rigs()
        self.assertEqual(len(rigs), 20)
        for key, rig in rigs.items():
            for d in study.ANGLES:
                coords = study.mapping(rig, d, 192)
                self.assertTrue(np.isfinite(coords).all())
                self.assertTrue((coords >= 0).all() and (coords <= 191).all())
                if d == 0:
                    np.testing.assert_array_equal(coords, study.GRID)
                target = rig["targets"][str(d)]
                for point in ("body", "shoulder"):
                    u, v = rig[point]
                    np.testing.assert_array_equal(coords[v, u], [u, v])
                if key == "ninja22_072" and d == 120:
                    self.assertLess(
                        np.linalg.norm(np.subtract(target, rig["shoulder"])), 7
                    )
                    continue
                picked = study.sample(coords, np.array(target))
                self.assertLess(np.linalg.norm(picked - rig["palm"]), 0.25, (key, d))

    def test_grids_use_common_pixel_centers(self):
        rig = study.rigs()["ninja21_048"]
        for side in (12, 24, 48, 192):
            grid = np.indices((side, side))[::-1].transpose(1, 2, 0)
            np.testing.assert_array_equal(study.mapping(rig, 0, side), grid)
            stride = 192 // side
            fields = study.mapping(rig, 90, side)
            ref = study.inverse(rig, 90, (grid + 0.5) * stride - 0.5)
            np.testing.assert_allclose(
                fields, ((ref + 0.5) / stride - 0.5).clip(0, side - 1), atol=1e-5
            )

    def test_actual_support_warp_and_pins(self):
        for key, rig in study.rigs().items():
            # A thin foreground ending at the palm. A wrong donor or mixed
            # coordinate system must not displace the pinned patches.
            line = np.linspace(rig["elbow"], rig["palm"], 55).round().astype(int)
            mask = np.zeros((192, 192), bool)
            mask[line[:, 1], line[:, 0]] = True
            region = study.support(rig, mask)
            for d in study.ANGLES[1:]:
                coords = study.mapping(rig, d, 192, region)
                for name, r in (("shoulder", 7), ("body", 12)):
                    pin = study.norm(study.GRID - rig[name]) <= r
                    np.testing.assert_array_equal(coords[pin], study.GRID[pin])
                target = rig["targets"][str(d)]
                picked = study.sample(coords, np.array(target))
                if (key, d) == ("ninja22_072", 120):
                    self.assertGreater(study.norm(picked - rig["palm"]), 10)
                else:
                    self.assertLess(study.norm(picked - rig["palm"]), 0.25, (key, d))

    def test_pin_drift_including_transparency(self):
        rig = study.rigs()["ninja21_012"]
        reference = np.full((192, 192, 4), 255, np.uint8)
        bent = reference.copy()
        x, y = rig["shoulder"]
        bent[y, x, 3] = 254
        x, y = rig["body"]
        bent[y, x, :3] = 0
        stats = study.anchor_stats(reference, bent, rig)
        self.assertEqual((stats["shoulder"], stats["body"]), (1, 1))
        self.assertEqual((stats["shoulder_max"], stats["body_max"]), (1, 255))
        self.assertEqual(
            study.summarize(
                [
                    dict(
                        stats,
                        tracked=True,
                        outside=0,
                        mae=0,
                        detail=None,
                        interior=0,
                        control_lines=0,
                        soft_control=0,
                        soft={"count": 0},
                        fold={"count": 0},
                    )
                ]
            )["joint"],
            0,
        )
