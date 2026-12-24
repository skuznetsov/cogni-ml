"""Check scene ownership controls without model weights or external assets."""

from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image

from scene_bodice_fixtures import BACKGROUNDS, CUTS, fixtures, upper_crop
from scene_pivot_trace import digest, read


class BodiceFixturesSpec(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.info = fixtures(cls.root)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def pixels(self, image):
        with Image.open(self.root / "frames" / (image + ".png")) as f:
            return np.asarray(f).copy()

    def test_design_and_content_addressing(self):
        info = self.info
        self.assertEqual(info, read(self.root / "design.json"))
        self.assertEqual(len(info["cases"]), 192)
        self.assertEqual(len(set(info["images"].values())), len(info["images"]))
        self.assertTrue(set(BACKGROUNDS["train"]).isdisjoint(BACKGROUNDS["test"]))
        for key, expected in info["images"].items():
            self.assertEqual(digest(self.root / "frames" / (key + ".png")), expected)
        for c in info["cases"].values():
            self.assertEqual(c["frame"], "frames/" + c["image"] + ".png")
            self.assertIn(c["upper"], info["images"])
            self.assertIn(c["image"], info["images"])

    def test_balanced_assignments_and_paired_views(self):
        groups = defaultdict(list)
        pairs = defaultdict(list)
        for c in self.info["cases"].values():
            groups[c["cut"], c["background"], c["condition"]].append(c)
            pairs[c["pair"]].append(c)
        self.assertEqual(len(groups), 16)
        self.assertEqual(len(pairs), 96)
        for (cut, bg, _), cases in groups.items():
            self.assertEqual(CUTS[cut][2], next(iter({c["split"] for c in cases})))
            self.assertIn(bg, BACKGROUNDS[CUTS[cut][2]])
            self.assertEqual(len(cases), 12)
            missing = Counter()
            controls = []
            for c in cases:
                t = c["truth"]
                self.assertEqual(len(set(i for i in t if i >= 0)), 3 - t.count(-1))
                if -1 in t:
                    self.assertEqual(t.count(-1), 1)
                    missing[t.index(-1), (set(range(3)) - set(t)).pop()] += 1
                else:
                    controls.append(t)
            self.assertEqual(missing, Counter({(i, j): 1 for i in range(3) for j in range(3)}))
            self.assertEqual(len(controls), 3)
            for i in range(3):
                self.assertEqual({t[i] for t in controls}, set(range(3)))
        for cases in pairs.values():
            self.assertEqual({c["condition"] for c in cases}, {"hidden", "visible"})
            a, b = cases
            self.assertEqual(a["truth"], b["truth"])
            if -1 not in a["truth"]:
                self.assertEqual(a["image"], b["image"])
                self.assertEqual(a["upper"], b["upper"])
            else:
                self.assertNotEqual(a["image"], b["image"])
            ap, bp = self.pixels(a["image"]), self.pixels(b["image"])
            np.testing.assert_array_equal(ap[:160], bp[:160])
            np.testing.assert_array_equal(ap[192:], bp[192:])

    def test_late_bend_erases_upper_route_evidence(self):
        with TemporaryDirectory() as tmp:
            late = fixtures(Path(tmp), late=True)
            self.assertEqual(len(late["cases"]), 48)
            self.assertEqual(len(late["images"]), 20)
            full, upper, groups = {}, {}, defaultdict(set)
            for c in late["cases"].values():
                self.assertEqual(c["condition"], "late")
                self.assertEqual(c["split"], "test")
                group = c["cut"], c["background"]
                missing = tuple(sorted(set(range(3)) - set(c["truth"])))
                self.assertEqual(full.setdefault((group, missing), c["image"]), c["image"])
                self.assertEqual(upper.setdefault(group, c["upper"]), c["upper"])
                groups[group].add(tuple(c["truth"]))
                original = self.info["cases"][c["pair"] + "-hidden"]
                with Image.open(Path(tmp) / c["frame"]) as f:
                    rgb = np.asarray(f)
                    np.testing.assert_array_equal(rgb[320:], self.pixels(original["image"])[320:])
            self.assertEqual(len(full), 16)
            self.assertEqual(len(upper), 4)
            self.assertTrue(all(len(truths) == 12 for truths in groups.values()))

    def test_sway_changes_only_the_exposed_waist(self):
        with TemporaryDirectory() as tmp:
            sway = fixtures(Path(tmp), sway=True)
            self.assertEqual(len(sway["cases"]), 48)
            for c in sway["cases"].values():
                other = self.info["cases"][c["pair"] + "-hidden"]
                self.assertEqual(c["truth"], other["truth"])
                self.assertIsNone(c["image"])
                self.assertEqual(c["split"], "test")
                orig = self.pixels(other["upper"])
                with Image.open(Path(tmp) / c["frame"]) as f:
                    moved = np.asarray(f)
                    np.testing.assert_array_equal(moved[:160], orig[:160])
                    np.testing.assert_array_equal(moved[192:256], orig[192:256])
                    np.testing.assert_array_equal(moved, upper_crop(moved))
                    self.assertFalse(np.array_equal(moved[191], orig[191]))

    def test_fixed_outer_regions_and_upper_views(self):
        tops = {}
        bottoms = {}
        for c in self.info["cases"].values():
            rgb = self.pixels(c["image"])
            self.assertEqual(rgb.shape, (512, 512, 3))
            np.testing.assert_array_equal(self.pixels(c["upper"]), upper_crop(rgb))
            group = c["cut"], c["background"]
            upper = rgb[:160].tobytes()
            self.assertEqual(tops.setdefault(group, upper), upper)
            empty = tuple(sorted(set(range(3)) - set(c["truth"])))
            lower = rgb[320:].tobytes()
            self.assertEqual(bottoms.setdefault((group, empty), lower), lower)
        self.assertEqual(len(tops), 8)
        self.assertEqual(len(bottoms), 32)
        self.assertEqual(len(set(tops.values())), 8)


if __name__ == "__main__":
    unittest.main()
