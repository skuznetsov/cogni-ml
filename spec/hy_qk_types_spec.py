import collections
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

import hy_qk_types as panel
from hy_pivot_encode import requests


class JointPanelSpec(unittest.TestCase):
    def test_rendered_centers_and_splits(self):
        rows = list(panel.joint_panel())
        counts = collections.Counter((kind, split) for kind, split, *_ in rows)
        for kind_index, kind in enumerate(panel.MECHANISMS, start=1):
            for split, count in (("reference", 24), ("repeat", 24), ("transfer", 12)):
                self.assertEqual(counts[kind, split], count)
                row = next(r for r in rows if r[0:2] == (kind, split))
                _, _, index, image, joint, extra = row
                self.assertEqual(index, 1000 if split == "repeat" else 0)
                source = (
                    panel.make_training(kind_index, index, "val")
                    if split == "transfer"
                    else panel.make_mechanism(kind, index)
                )
                joint_index = {"seesaw": 0, "slider": 2, "two_link_arm": 1}[kind]
                np.testing.assert_array_equal(image, source["image"])
                if kind == "two_link_arm":
                    np.testing.assert_array_equal(extra, source["joints"][[0, 2]])
                np.testing.assert_array_equal(joint, source["joints"][joint_index])

    def test_query_boundary(self):
        image = np.zeros((512, 512, 3), dtype=np.uint8)
        rows = [
            (
                "seesaw",
                "reference",
                0,
                image,
                np.array([100.5, 200.5]),
                np.zeros((2, 2)),
            )
        ]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "panel"
            with patch.object(panel, "joint_panel", return_value=iter(rows)):
                panel.generate(root)
            queries = requests(root)
            labels = json.loads((root / "labels.json").read_text())
            key = labels[0]["key"]
            self.assertEqual(
                labels, [dict(key=key, kind="seesaw", split="reference", index=0)]
            )
            self.assertEqual(set(queries[key]), {"image", "grab"})
            self.assertEqual(queries[key]["grab"], [50.25, 100.25])
            path = Path(queries[key]["image"])
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), path.stem)
            with Image.open(path) as image:
                self.assertEqual((image.size, image.mode), ((256, 256), "RGB"))
