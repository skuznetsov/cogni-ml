import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from scene_region_gallery import ARMS, build, caption_warning


def fixture(root):
    def write(relative, content):
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")

    write("generation/image.png", "surrogate image")
    write("clicks.json", "[]")
    for key, _, caption_file in ARMS:
        records = [
            {"id": "001", "click": [3, 4], "bbox": [1, 2, 6, 7], "area_pixels": 15},
            {"id": "002", "click": [8, 8], "bbox": [0, 0, 10, 10], "area_pixels": 80},
        ]
        if key != "regions":
            records[0]["parent"] = {"reason": "no_agreement", "candidates": []}
        write(f"{key}/stats.json", json.dumps({"source_size": [10, 10], "regions": records}))
        for record in records:
            for folder in (
                ("masks", "crops") if key == "regions" else ("masks", "crops", "children")
            ):
                write(f'{key}/{folder}/{record["id"]}.png', "surrogate image")
        write(
            caption_file,
            json.dumps(
                {
                    "results": [
                        {"index": 0, "caption": '<script>alert("x")</script> & text'},
                        {"index": 1, "caption": "Second caption"},
                        {"index": 2, "caption": "Unused extra"},
                    ]
                }
            ),
        )


class SceneRegionGallerySpec(unittest.TestCase):
    def test_repeating_answers_get_an_explicit_warning(self):
        self.assertTrue(caption_warning("a blue bag " * 3))
        self.assertFalse(caption_warning("A red dress with a white polka dot pattern."))

    def test_offline_report_and_escaping(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fixture(root)
            page = build(root).read_text(encoding="utf-8")
            self.assertIn("&lt;script&gt;alert(&quot;x&quot;)&lt;/script&gt; &amp; text", page)
            self.assertNotIn('<script>alert("x")</script>', page)
            self.assertNotIn("Unused extra", page)
            self.assertIn("Background-like", page)
            self.assertIn("80.00% of frame", page)
            self.assertIn('src="parents/masks/001.png"', page)
            self.assertIn('src="grid/children/001.png"', page)
            self.assertIn('href="grid-blind.json"', page)
            self.assertIn('href="clicks.json"', page)
            self.assertEqual(page.count('class="spot"'), 2)
            self.assertEqual(page.count('class="detail"'), 6)
            self.assertNotIn("https://", page)

    def test_requires_all_arms_before_writing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fixture(root)
            (root / "grid/stats.json").unlink()
            with self.assertRaises(FileNotFoundError):
                build(root)
            self.assertFalse((root / "clicks.html").exists())

    def test_mismatched_clicks_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fixture(root)
            path = root / "grid/stats.json"
            stats = json.loads(path.read_text())
            stats["regions"][0]["click"] = [1, 1]
            path.write_text(json.dumps(stats))
            with self.assertRaises(ValueError):
                build(root)


if __name__ == "__main__":
    unittest.main()
