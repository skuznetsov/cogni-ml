"""Integration checks for crossed forward scenes against archived v69/v70 inputs."""

from collections import defaultdict
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image

from scene_forward_fixtures import DRAPES, PULLS, ROLLS, fixtures, validate
from scene_neutral_fixtures import upstream
from scene_pivot_trace import digest, read

LAB = Path(os.environ.get("LAB", "."))
PRIOR = LAB / "graph-v69"
PREVIOUS = LAB / "graph-v70"


@unittest.skipUnless(
    (PRIOR / "design.json").is_file() and (PREVIOUS / "design.json").is_file(),
    "Archived graph-v69/v70 fixtures are not available",
)
class ForwardFixturesSpec(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.prior = read(PRIOR / "design.json")
        cls.previous = read(PREVIOUS / "design.json")
        cls.info = fixtures(cls.root, PRIOR, PREVIOUS)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_inventory_and_replay_sources(self):
        info = self.info
        self.assertEqual(info, read(self.root / "design.json"))
        self.assertEqual(len(info["cases"]), 120)
        self.assertEqual(len(info["replay"]), 2)
        self.assertEqual(len(info["images"]), 122)
        self.assertEqual(
            info["replay"],
            {
                "replay-train-halter-wood-00-0": "train-halter-wood-00-0",
                "replay-train-puff-knit-00-0": "train-puff-knit-00-0",
            },
        )
        for name, expected in info["images"].items():
            self.assertRegex(name, r"^[A-Za-z0-9_-]+$")
            self.assertEqual(digest(self.root / "frames" / (name + ".png")), expected)
        for alias, source in info["replay"].items():
            self.assertEqual(
                digest(self.root / "frames" / (alias + ".png")),
                self.prior["images"][source],
            )

    def test_crossed_axes_are_independent_per_waist(self):
        groups = defaultdict(list)
        for key, case in self.info["cases"].items():
            self.assertTrue(key.startswith("grid-"))
            self.assertEqual(case["upper"], key)
            self.assertEqual(case["split"], "train")
            groups[case["cut"], case["background"], case["roll"]].append(case)

        self.assertEqual(len(groups), 8)
        self.assertEqual({key[2] for key in groups}, set(ROLLS))
        expected = {(drape, signed) for drape in DRAPES for signed in PULLS}
        for group, rows in groups.items():
            self.assertEqual(len(rows), 15, group)
            self.assertEqual({case["group"] for case in rows}, {rows[0]["group"]})
            self.assertEqual(len({case["top"] for case in rows}), 1)
            orderings = []
            for waist in range(3):
                observed = [(case["drift"][waist], case["signed"][waist]) for case in rows]
                self.assertEqual(set(observed), expected, (group, waist))
                self.assertEqual(len(observed), len(set(observed)), (group, waist))
                orderings.append(tuple(observed))
            self.assertEqual(len(set(orderings)), 3, group)
        validate(self.info)

    def test_each_generated_image_matches_its_v70_mask_raw(self):
        groups = {}
        for case in self.info["cases"].values():
            group = case["cut"], case["background"], case["roll"]
            groups[group] = case["top"]
        self.assertEqual(len(set(groups.values())), 8)
        for case in self.info["cases"].values():
            name = case["upper"]
            with Image.open(self.root / "frames" / (name + ".png")) as image:
                rgb = np.asarray(image.convert("RGB")).copy()
            top_name = case["top"]
            with Image.open(PREVIOUS / "frames" / (top_name + ".png")) as image:
                expected = np.asarray(image.convert("RGB")).copy()
            np.testing.assert_array_equal(upstream(rgb, case["tops"]), expected)

    def test_validator_rejects_unsafe_image_ids(self):
        broken = {
            "images": dict(self.info["images"]),
            "cases": dict(self.info["cases"]),
            "replay": dict(self.info["replay"]),
        }
        broken["images"]["grid-halter-wood-+4-00"] = "irrelevant"
        with self.assertRaisesRegex(ValueError, "Unsafe image ID"):
            validate(broken)

    def test_validator_rejects_a_broken_waist_grid_and_mask_identity(self):
        broken = {
            "images": dict(self.info["images"]),
            "cases": {key: dict(case) for key, case in self.info["cases"].items()},
            "replay": dict(self.info["replay"]),
        }
        case = next(iter(broken["cases"].values()))
        case["drift"] = list(case["drift"])
        case["drift"][0] = 99
        with self.assertRaisesRegex(ValueError, "independent waist grid"):
            validate(broken)

        broken = {
            "images": dict(self.info["images"]),
            "cases": {key: dict(case) for key, case in self.info["cases"].items()},
            "replay": dict(self.info["replay"]),
        }
        first, second = list(broken["cases"].values())[:2]
        second["top"] = "different-mask"
        with self.assertRaisesRegex(ValueError, "Mask identity"):
            validate(broken)


if __name__ == "__main__":
    unittest.main()
