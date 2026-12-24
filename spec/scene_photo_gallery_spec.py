"""Focused checks for the offline real-photo drag viewer."""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest import TestCase

from scene_photo_gallery import gallery_data, write


def coefficients():
    return [[[[0.0] * 32 for _ in range(32)] for _ in range(2)] for _ in range(5)]


def fixture(root):
    (root / "frames").mkdir(parents=True)
    cases = []
    for index in range(2):
        source = f"frames/source-{index}.png"
        after = f"frames/after-{index}.png"
        (root / source).write_bytes(b"local source placeholder")
        (root / after).write_bytes(b"local observed placeholder")
        first = coefficients()
        first[0][0][4][2] = 1.0
        first[1][1][4][2] = 1.0
        methods = {
            "linear": {
                "coeff": first,
                "mobile": 3.25,
                "fixed": 0.75,
                "grip_error": 1.5,
            }
        }
        if index == 0:
            methods["still"] = {
                "coeff": coefficients(),
                "mobile": 4.0,
                "fixed": 0.0,
                "grip_error": 2.0,
            }
        cases.append(
            {
                "id": f"case-{index}",
                "title": f"Room detail {index}",
                "source": source,
                "after": after,
                "grip": [20, 24],
                "drag": [8, -4],
                "points": [
                    {"name": "moving edge", "xy": [40, 72], "end": [49, 67], "role": "mobile"},
                    {"name": "wall point", "xy": [120, 120], "end": [120, 120], "role": "fixed"},
                ],
                "methods": methods,
            }
        )
    (root / "results.json").write_text(
        json.dumps(
            {
                "cases": cases,
                "credits": [
                    {
                        "name": "Middlebury scene",
                        "url": "https://example.test/source",
                        "author": "Dataset authors",
                        "license": "Dataset page",
                        "license_url": "https://example.test/license",
                    }
                ],
                "descriptions": {
                    "linear": "A local affine flow model.",
                    "still": "A zero-motion baseline.",
                },
            }
        ),
        encoding="utf-8",
    )


def single_photo_fixture(root):
    (root / "frames").mkdir(parents=True)
    source = "frames/source-only.png"
    (root / source).write_bytes(b"local source placeholder")
    case = {
        "id": "source-only",
        "title": "Single photo experiment",
        "source": source,
        "after": None,
        "grip": [120, 140],
        "drag": [18, -7],
        "points": [],
        "methods": {"coeff-only": {"coeff": coefficients()}},
    }
    (root / "results.json").write_text(
        json.dumps({"cases": [case], "credits": [], "descriptions": {}}),
        encoding="utf-8",
    )


class ScenePhotoGalleryTest(TestCase):
    def test_payload_and_html_keep_cases_methods_observations_and_credits(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fixture(root)
            payload = gallery_data(root)

            self.assertEqual([case["id"] for case in payload["cases"]], ["case-0", "case-1"])
            self.assertEqual(list(payload["cases"][0]["methods"]), ["linear", "still"])
            self.assertEqual(list(payload["cases"][1]["methods"]), ["linear"])
            self.assertEqual(payload["cases"][0]["points"][0]["end"], [49.0, 67.0])
            self.assertEqual(payload["credits"][0]["license"], "Dataset page")

            write(root)
            html = (root / "index.html").read_text(encoding="utf-8")
            self.assertIn('<html lang="en">', html)
            self.assertIn("source-0.png", html)
            self.assertIn("after-0.png", html)
            self.assertIn("A local affine flow model.", html)
            self.assertIn("Dataset page", html)
            self.assertIn("Mobile endpoint error", html)
            self.assertIn("Numbered markers are manual observations", html)
            self.assertIn("Images were cropped and scaled for this study", html)
            self.assertIn("Math.floor(point[0] / 16)", html)
            self.assertIn("Math.floor(point[1] / 16)", html)
            self.assertIn("dx * dx / 64", html)
            self.assertIn("dx * dy / 64", html)
            self.assertIn("dy * dy / 64", html)
            self.assertIn("coeff[k][channel][iy][ix]", html)
            self.assertIn("drawReferences(hasReference && !customTrial)", html)
            self.assertNotIn("<script src=", html)

    def test_single_photo_case_has_no_reference_or_score_payload(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            single_photo_fixture(root)
            payload = gallery_data(root)

            case = payload["cases"][0]
            self.assertIsNone(case["after"])
            self.assertEqual(case["points"], [])
            self.assertEqual(list(case["methods"]["coeff-only"]), ["coeff"])

            write(root)
            html = (root / "index.html").read_text(encoding="utf-8")
            self.assertIn('"after":null', html)
            self.assertIn("fieldToggle.checked = activeCase.after === null", html)
            self.assertIn('photoCards.classList.toggle("single", !activeCase.after)', html)
            self.assertIn("no scores are shown", html)

    def test_cli_writes_index_html_into_the_requested_root(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "photos"
            root.mkdir()
            fixture(root)
            script = Path(__file__).parents[1] / "scripts" / "scene_photo_gallery.py"
            env = os.environ.copy()
            env["PYTHONPATH"] = str(script.parent) + os.pathsep + env.get("PYTHONPATH", "")
            subprocess.run(
                [sys.executable, str(script), str(root)],
                check=True,
                capture_output=True,
                text=True,
                env=env,
            )
            self.assertTrue((root / "index.html").is_file())

    def test_assets_cannot_escape_the_gallery_root(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fixture(root)
            data = json.loads((root / "results.json").read_text(encoding="utf-8"))
            data["cases"][0]["source"] = "../outside.png"
            (root / "results.json").write_text(json.dumps(data), encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "stay inside the gallery root"):
                gallery_data(root)


if __name__ == "__main__":
    import unittest

    unittest.main()
