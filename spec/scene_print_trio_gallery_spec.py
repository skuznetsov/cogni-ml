"""Offline contract checks for the Scene Lab 64 gallery."""

import json
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import scene_print_trio_gallery as gallery

ROOT = Path(__file__).resolve().parents[1]


def fixture():
    points = [[50, 80], [200, 80], [400, 80]]
    skirts = [[50, 380], [200, 380], [400, 380]]
    cases = {
        "partial": dict(
            frame="frames/partial.png", tops=points, skirts=skirts, truth=[0, -1, 2], layout="A"
        ),
        "full": dict(
            frame="frames/full.png", tops=points, skirts=skirts, truth=[2, 1, 0], layout="B"
        ),
    }
    return dict(
        seeds=[10, 20],
        cases=cases,
        models={
            "qwen": dict(
                methods={"frozen": "Frozen"},
                predictions={
                    "10": {"partial": {"frozen": [2, -1, 0]}, "full": {"frozen": [2, 1, 0]}},
                    "20": {"partial": {"frozen": [-1, -1, 2]}},
                },
            ),
            "ideo": dict(methods={"other": "</script><b>label"}, predictions={}),
        },
    )


class GalleryTest(unittest.TestCase):
    def test_scores_and_coverage(self):
        data = fixture()
        gallery.validate(data)
        counts = gallery.summarize(data)["qwen"]["frozen"]
        self.assertEqual(
            counts,
            dict(partial=2, partial_exact=0, missing_owner=1, full=1, full_exact=1, absent=1),
        )
        self.assertEqual(gallery.summarize(data)["ideo"]["other"]["absent"], 4)

    def test_build_and_escape(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "results.json").write_text(json.dumps(fixture()))
            subprocess.run(
                [sys.executable, str(ROOT / "scripts/scene_print_trio_gallery.py"), str(root)],
                check=True,
            )
            page = (root / "index.html").read_text()
            report = re.search(r"const report=(.*), data=report.data", page).group(1)
            self.assertNotIn("</script>", report)
            self.assertEqual(json.loads(report)["data"], fixture())
            self.assertIn('id="reveal"', page)

    def test_deterministic_rows_once_and_bad_denominator_rejected(self):
        data = fixture()
        item = data["models"]["qwen"]
        item["deterministic"] = ["frozen"]
        item["predictions"]["20"] = item["predictions"]["10"]
        counts = gallery.summarize(data)["qwen"]["frozen"]
        self.assertEqual(counts["partial"], 1)
        self.assertEqual(counts["full_exact"], 1)
        item["counts"] = {"frozen": dict(counts, partial=2)}
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "results.json").write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                gallery.build(root)

    def test_reject_invalid_inputs(self):
        for key, value in [("truth", [0, 1]), ("tops", [[0, 0]]), ("frame", "../outside.png")]:
            with self.subTest(key=key):
                data = fixture()
                data["cases"]["partial"][key] = value
                with self.assertRaises(ValueError):
                    gallery.validate(data)


if __name__ == "__main__":
    unittest.main()
