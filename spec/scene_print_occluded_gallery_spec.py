"""Offline checks for the occluded three-dress gallery."""

import json
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import scene_print_occluded_gallery as gallery

ROOT = Path(__file__).resolve().parents[1]


def fixture():
    cases = {
        key: dict(
            frame=f"frames/{key}.png",
            clear=f"clear/{key}.png",
            opaque=f"opaque/{key}.png",
            layout="A",
            tops=[[50, 80], [200, 80], [400, 80]],
            skirts=[[50, 380], [200, 380], [400, 380]],
            truth=truth,
        )
        for key, truth in [("a00", [0, 1, 2]), ("a01", [1, 0, 2])]
    }
    return dict(
        seeds=[10, 20],
        cases=cases,
        models={
            "qwen": dict(
                methods={"attn": "Attention", "visible": "</script>geometry"},
                deterministic=["visible"],
                predictions={
                    "10": {
                        "a00": {"attn": [0, 1, 2], "visible": [0, 1, 2]},
                        "a01": {"attn": [0, 1, 2], "visible": [0, 1, 2]},
                    },
                    "20": {"a00": {"attn": [0, 1, 2]}},
                },
            )
        },
    )


class OccludedGalleryTest(unittest.TestCase):
    def test_validation(self):
        gallery.validate_occlusion(fixture())
        for field, value in [("clear", "../clear.png"), ("opaque", "/tmp/x"), ("clear", None)]:
            with self.subTest(field=field, value=value):
                data = fixture()
                data["cases"]["a00"][field] = value
                with self.assertRaises(ValueError):
                    gallery.validate_occlusion(data)

    def test_identical_opaque_images_with_different_truth(self):
        data = fixture()
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "opaque").mkdir()
            for key in data["cases"]:
                (root / f"opaque/{key}.png").write_bytes(b"same image")
            self.assertEqual(
                gallery.opaque_twins(root, data["cases"]), {"a00": ["a01"], "a01": ["a00"]}
            )
            (root / "opaque/a01.png").write_bytes(b"different image")
            self.assertEqual(gallery.opaque_twins(root, data["cases"]), {"a00": [], "a01": []})

    def test_cli_embeds_shared_scores_and_safe_report(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            data = fixture()
            (root / "results.json").write_text(json.dumps(data))
            subprocess.run(
                [sys.executable, str(ROOT / "scripts/scene_print_occluded_gallery.py"), str(root)],
                check=True,
            )
            page = (root / "index.html").read_text()
            report = re.search(r"const report=(.*), data=report.data", page).group(1)
            self.assertNotIn("</script>", report)
            parsed = json.loads(report)
            self.assertEqual(parsed["data"], data)
            self.assertEqual(parsed["summaries"]["qwen"]["visible"]["full"], 2)
            self.assertIn('id="view"', page)
            self.assertIn('if(view==="opaque"){$("overlay").replaceChildren();return}', page)
            self.assertIn("Predictions use only the partly obscured image", page)

    def test_inconsistent_counts_rejected(self):
        data = fixture()
        data["models"]["qwen"]["counts"] = {"visible": {"full": 99}}
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "results.json").write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                gallery.build(root)


if __name__ == "__main__":
    unittest.main()
