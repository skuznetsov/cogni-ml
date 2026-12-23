import json
import sys
from pathlib import Path
import tempfile
import unittest

from PIL import Image, ImageDraw

from scene_region_click import (
    background_like,
    choose_parent,
    extract,
    grid_points,
    read_clicks,
    write_crop,
)


class RegionClickTests(unittest.TestCase):
    def test_scene_grid_selects_largest_supported_enclosure_and_flags_background(self):
        self.assertEqual(len(grid_points(128, 128)), 64)
        self.assertEqual(len(grid_points(2, 2)), 4)
        self.assertTrue(background_like(Image.new("L", (128, 128), 255)))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            Image.new("RGB", (128, 128), "red").save(root / "input.png")
            worker = root / "worker"
            worker.write_text(
                "#!"
                + sys.executable
                + """
import json, sys
from PIL import Image, ImageDraw
for i, line in enumerate(sys.stdin):
    request = json.loads(line)
    assert len(request["points"]) == 1
    x, y = map(int, request["points"][0][1:].split(","))
    mask = Image.new("L", (128, 128))
    draw = ImageDraw.Draw(mask)
    if request["id"] in ("1", "2"):
        draw.rectangle((60, 60, 61, 61), fill=255)
    elif (x, y) in ((40, 40), (88, 88)):
        draw.rectangle((39, 39, 89, 89), fill=255)
    elif (x, y) in ((56, 56), (72, 72)):
        draw.rectangle((50, 50, 78, 78), fill=255)
    else:
        draw.rectangle((0, 0, 127, 127), fill=255)
    mask.save(request["output"])
    print(json.dumps({"id": request["id"], "ok": True, "hit": i > 0}), flush=True)
"""
            )
            worker.chmod(0o755)
            stats = extract(
                root / "input.png",
                [[60, 60], [61, 60]],
                root / "out",
                worker,
                root,
                scene_parent=True,
            )
            self.assertEqual(len(stats["scene_grid"]), 64)
            self.assertEqual(len(list((root / "out/grid").glob("*.png"))), 64)
            self.assertTrue(stats["scene_grid"][0]["background_like"])
            for region in stats["regions"]:
                self.assertEqual(region["parent"]["reason"], "parent_selected")
                self.assertEqual(region["area_pixels"], 51 * 51)
                self.assertFalse(region["background_like"])
            with self.assertRaises(ValueError):
                extract(
                    root / "input.png",
                    [[60, 60]],
                    root / "other",
                    worker,
                    root,
                    parent=True,
                    scene_parent=True,
                )

    def test_scene_grid_preserves_child_when_no_supported_proposal(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            Image.new("RGB", (17, 19), "red").save(root / "input.png")
            worker = root / "worker"
            worker.write_text(
                "#!"
                + sys.executable
                + """
import json, sys
from PIL import Image
for line in sys.stdin:
    request = json.loads(line)
    mask = Image.new("L", (17, 19), 255 if request["id"].startswith("grid-") else 0)
    if request["id"] == "1":
        mask.putpixel((8, 9), 255)
    mask.save(request["output"])
    print(json.dumps({"id": request["id"], "ok": True}), flush=True)
"""
            )
            worker.chmod(0o755)
            stats = extract(
                root / "input.png", [[8, 9]], root / "out", worker, root, scene_parent=True
            )
            region = stats["regions"][0]
            self.assertEqual(region["parent"]["reason"], "no_agreement")
            self.assertEqual(region["area_pixels"], 1)
            self.assertFalse(region["background_like"])

    def test_parent_selection_requires_eligible_agreement(self):
        child = Image.new("L", (100, 100))
        ImageDraw.Draw(child).rectangle((49, 49, 50, 50), fill=255)
        parent = Image.new("L", child.size)
        ImageDraw.Draw(parent).rectangle((46, 46, 53, 53), fill=255)
        near = parent.copy()
        ImageDraw.Draw(near).rectangle((46, 54, 53, 54), fill=255)
        too_large = Image.new("L", child.size, 255)
        selected, decision = choose_parent(
            child,
            (50, 50),
            [
                (0, (47, 50), parent),
                (1, (53, 50), near),
                (2, (50, 47), parent),
                (3, (50, 53), too_large),
            ],
        )
        self.assertEqual(decision["reason"], "parent_selected")
        self.assertEqual(decision["agreement"], [0, 1, 2])
        self.assertFalse(decision["neighbors"][3]["eligible"])
        self.assertEqual(selected.tobytes(), parent.tobytes())
        selected, decision = choose_parent(child, (50, 50), [(0, (47, 50), parent)])
        self.assertIsNone(selected)
        self.assertEqual(decision["reason"], "no_agreement")

    def test_parent_mode_queries_four_independent_neighbors(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            Image.new("RGB", (100, 100), "red").save(root / "input.png")
            worker = root / "worker"
            worker.write_text(
                "#!"
                + sys.executable
                + """
import json, sys
from PIL import Image, ImageDraw
for i, line in enumerate(sys.stdin):
    request = json.loads(line)
    assert len(request["points"]) == 1
    x, y = map(int, request["points"][0][1:].split(","))
    mask = Image.new("L", (100, 100))
    if (x, y) == (50, 50):
        ImageDraw.Draw(mask).rectangle((49, 49, 50, 50), fill=255)
    else:
        assert (x, y) in ((47, 50), (53, 50), (50, 47), (50, 53))
        ImageDraw.Draw(mask).rectangle((46, 46, 53, 53), fill=255)
    mask.save(request["output"])
    print(json.dumps({"id": request["id"], "ok": True, "hit": i > 0}), flush=True)
"""
            )
            worker.chmod(0o755)
            stats = extract(root / "input.png", [[50, 50]], root / "out", worker, root, parent=True)
            region = stats["regions"][0]
            self.assertEqual(region["parent"]["reason"], "parent_selected")
            self.assertEqual(region["parent"]["child_area"], 4)
            self.assertEqual(region["area_pixels"], 64)
            self.assertTrue((root / "out/children/001.png").exists())
            with Image.open(root / "out/masks/001.png") as mask:
                self.assertEqual(mask.histogram()[255], 64)

    def test_click_validation(self):
        self.assertEqual(read_clicks([[0, 2]], 3, 3), [[0, 2]])
        for clicks in ([], [[3, 0]], [[-1, 0]], [[True, 0]], [[1]], ["1,2"]):
            with self.assertRaises(ValueError):
                read_clicks(clicks, 3, 3)

    def test_crop_preserves_only_masked_pixels_and_strips_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = Image.new("RGB", (8, 6), (21, 42, 63))
            mask = Image.new("L", source.size)
            mask.putpixel((3, 2), 255)
            mask.save(root / "mask.png")
            geometry = write_crop(source, root / "mask.png", root / "crop.png", 1)
            self.assertEqual(
                geometry, {"bbox": [3, 2, 4, 3], "crop_bbox": [2, 1, 5, 4], "area_pixels": 1}
            )
            with Image.open(root / "crop.png") as crop:
                self.assertEqual(crop.getpixel((1, 1)), (21, 42, 63))
                self.assertEqual(crop.getpixel((0, 0)), (127, 127, 127))
                self.assertFalse(crop.info)

    def test_resident_protocol_and_empty_masks(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            Image.new("RGB", (10, 10), "red").save(root / "input.png")
            worker = root / "worker"
            worker.write_text(
                "#!"
                + sys.executable
                + """
import json, sys
from PIL import Image
for i, line in enumerate(sys.stdin):
    request = json.loads(line)
    assert len(request["points"]) == 1
    x, y = map(int, request["points"][0][1:].split(","))
    with Image.open(request["image"]) as source:
        mask = Image.new("L", source.size)
    if x != 0:
        mask.putpixel((x, y), 255)
    mask.save(request["output"])
    print(json.dumps({"id": request["id"], "ok": True, "hit": i > 0,
                      "load_us": 1, "encode_us": 1 if i == 0 else 0,
                      "decode_us": 2}), flush=True)
"""
            )
            worker.chmod(0o755)
            stats = extract(
                root / "input.png", [[2, 3], [0, 0]], root / "out", worker, root, padding=1
            )
            self.assertFalse(stats["regions"][0]["worker"]["hit"])
            self.assertTrue(stats["regions"][1]["worker"]["hit"])
            self.assertEqual(stats["regions"][1]["area_pixels"], 0)
            self.assertTrue((root / "out/crops/001.png").exists())
            self.assertFalse((root / "out/crops/002.png").exists())
            self.assertTrue((root / "out/masks/002.png").exists())
            self.assertEqual(json.loads((root / "out/stats.json").read_text()), stats)
            with self.assertRaises(ValueError):
                extract(root / "input.png", [[2, 3]], root / "out", worker, root)


if __name__ == "__main__":
    unittest.main()
