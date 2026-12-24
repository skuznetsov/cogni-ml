"""Offline contract checks for Scene Lab 66."""

import json
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import scene_print_transfer_gallery as gallery

ROOT = Path(__file__).resolve().parents[1]


def fixture():
    def case(family, truth):
        return dict(
            frame="frames/scene.png",
            clear="clear/scene.png",
            opaque="opaque/scene.png",
            family=family,
            origin="a00",
            layout="A",
            truth=truth,
            tops=[[96, 144], [240, 144], [400, 144]],
            skirts=[[112, 352], [272, 352], [416, 352]],
            group="blind0",
        )

    return dict(
        seeds=[9017, 35161],
        cases={"curve_a00": case("curve", [0, -1, 2]), "base_a00": case("base", [2, 1, 0])},
        models={
            "qwen": dict(
                predictions={
                    "9017": {
                        "curve_a00": dict(edge=[0, 2, -1], shift_edge=[0, -1, 2]),
                        "base_a00": dict(edge=[2, 1, 0], shift_edge=[1, 2, 0]),
                    },
                    "35161": {"curve_a00": dict(edge=[-1, 1, 2], shift_edge=[0, -1, 2])},
                }
            ),
            "ideo": dict(predictions={}),
        },
    )


class GalleryTest(unittest.TestCase):
    def test_family_scores_and_missing_predictions(self):
        data = fixture()
        gallery.validate(data)
        scores = gallery.summarize(data)
        self.assertEqual(
            scores["qwen"]["curve"]["edge"],
            dict(partial=2, partial_exact=0, lone_top=0, full=0, full_exact=0, absent=0),
        )
        self.assertEqual(scores["qwen"]["curve"]["shift_edge"]["partial_exact"], 2)
        self.assertEqual(scores["qwen"]["base"]["edge"]["full_exact"], 1)
        self.assertEqual(scores["qwen"]["base"]["edge"]["absent"], 1)
        self.assertEqual(scores["ideo"]["curve"]["edge"]["absent"], 2)

    def test_detected_scores_do_not_fall_back_to_free_predictions(self):
        data = fixture()
        record = data["models"]["qwen"]["predictions"]["9017"]["curve_a00"]
        record["slots_edge"] = [0, -1, 2]
        scores = gallery.summarize(data, "slots_")["qwen"]["curve"]
        self.assertEqual(scores["edge"]["partial_exact"], 1)
        self.assertEqual(scores["edge"]["absent"], 1)
        self.assertEqual(scores["shift_edge"]["absent"], 2)

    def test_cli_embeds_safe_json(self):
        data = fixture()
        data["cases"]["curve_a00"]["origin"] = "</script><b>"
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "results.json").write_text(json.dumps(data))
            subprocess.run(
                [sys.executable, str(ROOT / "scripts/scene_print_transfer_gallery.py"), str(root)],
                check=True,
            )
            page = (root / "index.html").read_text()
            report = re.search(r"const report=(.*), data=report.data", page).group(1)
            self.assertNotIn("</script>", report)
            self.assertEqual(json.loads(report)["data"], data)
            for control in (
                "model",
                "seed",
                "family",
                "origin",
                "scene",
                "view",
                "rescue",
                "broken",
                "slots",
            ):
                self.assertIn(f'id="{control}"', page)

    def test_reject_invalid_inputs(self):
        for key, value in [
            ("frame", "../outside.png"),
            ("opaque", "/outside.png"),
            ("tops", [[0, 0]]),
            ("truth", [0, 1]),
            ("family", "unknown"),
        ]:
            with self.subTest(key=key):
                data = fixture()
                data["cases"]["curve_a00"][key] = value
                with self.assertRaises(ValueError):
                    gallery.validate(data)
        data = fixture()
        data["models"]["qwen"]["predictions"]["9017"]["curve_a00"]["edge"] = [0, 3, 1]
        with self.assertRaises(ValueError):
            gallery.validate(data)


if __name__ == "__main__":
    unittest.main()
