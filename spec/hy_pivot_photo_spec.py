"""Checks for matched photographic pivot counterfactuals."""

import os
from pathlib import Path
import unittest
import tempfile
import cv2

import numpy as np

from hy_pivot_photo import POSES, photo_cases


class PhotoPivotSpec(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if "HY_PIVOT_LAB" in os.environ:
            cls.lab = Path(os.environ["HY_PIVOT_LAB"])
            return
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.lab = Path(folder.name)
        rng = np.random.default_rng(1021)
        for _, name, *_ in POSES:
            path = cls.lab / name
            path.parent.mkdir(parents=True, exist_ok=True)
            image = rng.integers(0, 256, (192, 192, 3), dtype=np.uint8)
            if not cv2.imwrite(str(path), image):
                raise OSError(path)

    def test_pairs_have_identical_endpoints_and_distinct_motion(self):
        for markers in (False, True):
            rows = photo_cases(self.lab, markers=markers)
            self.assertEqual(len(rows), 8)
            self.assertEqual(len({r["id"] for r in rows}), 8)
            for a, b in zip(rows[::2], rows[1::2]):
                self.assertEqual(a["pair"], b["pair"])
                self.assertEqual(a["points"], b["points"])
                self.assertEqual({a["answer"], b["answer"]}, {0, 1})
                for r in (a, b):
                    self.assertEqual(r["frames"].shape, (8, 256, 256, 3))
                    self.assertEqual(r["frames"].dtype, np.uint8)
                    for i in (1, 2, 3, 7):
                        np.testing.assert_array_equal(r["frames"][0], r["frames"][i])
                    self.assertGreater(
                        np.abs(r["frames"][4].astype(int) - r["frames"][0]).sum(), 0
                    )
                np.testing.assert_array_equal(a["frames"][0], b["frames"][0])
                self.assertGreater(
                    np.abs(a["frames"][5].astype(int) - b["frames"][5]).sum(), 0
                )

    def test_pose_directions_are_balanced(self):
        rows = photo_cases(self.lab)
        for group in ("ninja", "carton"):
            self.assertEqual(
                sorted(r["angle_sign"] for r in rows if r["group"] == group),
                [-1, -1, 1, 1],
            )

    def test_mounts_only_change_the_two_gap_locations(self):
        from hy_pivot_photo import mounted_cases

        rows = mounted_cases(self.lab)
        self.assertEqual(len(rows), 8)
        for a, b in zip(rows[::2], rows[1::2]):
            self.assertEqual(a["points"], b["points"])
            self.assertEqual(a["gaps"], b["gaps"])
            delta = np.any(a["frames"][0] != b["frames"][0], axis=-1)
            allowed = np.zeros((256, 256), bool)
            for x, y in a["gaps"]:
                allowed[y - 13 : y + 13, x - 4 : x + 5] = True
                self.assertTrue(delta[y - 5 : y + 5, x - 2 : x + 3].any())
            self.assertFalse((delta & ~allowed).any())
            for row in (a, b):
                for i in (1, 2, 3, 7):
                    np.testing.assert_array_equal(row["frames"][0], row["frames"][i])
                for x, y in row["points"]:
                    np.testing.assert_array_equal(
                        row["frames"][:, y, x],
                        np.broadcast_to(row["frames"][0, y, x], (8, 3)),
                    )
