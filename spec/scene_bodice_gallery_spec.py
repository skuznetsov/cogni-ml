"""Offline contract checks for the bodice gallery."""

import json
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import scene_bodice_gallery as gallery

ROOT = Path(__file__).resolve().parents[1]


def fixture():
    cases = {}
    for pair, truth in (("loose", [-1, 0, 2]), ("attached", [2, 0, 1])):
        for condition in gallery.CONDITIONS:
            cases[f"{pair}-{condition}"] = dict(
                frame=f"frames/{pair}-{condition}.png",
                upper=f"{pair}-{condition}",
                cut="wrap",
                background="brick",
                split="test",
                condition=condition,
                truth=truth,
                tops=[[96, 160], [240, 160], [400, 160]],
                pair=pair,
            )
    cases["training"] = dict(cases["loose-hidden"], split="train", pair="training")
    design = dict(cases=cases, images={})

    def measurement(pred, best):
        return dict(scores=[0.9, 0.1, 0.2], pred=pred, best=best)

    results = dict(
        seeds=[9017, 35161, 52489],
        models={
            "qwen": dict(
                predictions={
                    "9017": {
                        "loose-hidden": dict(full=measurement(-1, 0), upper=measurement(0, 0)),
                        "attached-hidden": dict(full=measurement(-1, 2)),
                        "loose-visible": dict(full=measurement(0, 0)),
                    },
                    "clean": {"attached-visible": dict(far=measurement(1, 1))},
                }
            ),
            "ideo": dict(predictions={}),
        },
    )
    return design, results


class GalleryTest(unittest.TestCase):
    def test_counts_distinguish_forced_rejection_complete_and_missing(self):
        design, results = fixture()
        gallery.validate(design, results)
        sums = gallery.summarize(design, results)
        self.assertEqual(
            sums["qwen"]["9017"]["full"]["hidden"],
            dict(forced=1, loose=1, rejected=1, attached=1, complete=1, recorded=2, missing=0),
        )
        self.assertEqual(
            sums["qwen"]["9017"]["full"]["visible"],
            dict(forced=1, loose=1, rejected=0, attached=0, complete=1, recorded=1, missing=1),
        )
        self.assertEqual(sums["ideo"]["clean"]["far"]["visible"]["missing"], 2)
        self.assertEqual(sums["qwen"]["clean"]["far"]["visible"]["complete"], 0)

    def test_cli_embeds_safe_offline_report(self):
        design, results = fixture()
        for condition in gallery.CONDITIONS:
            design["cases"]["loose-" + condition]["background"] = "</script><b>"
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "design.json").write_text(json.dumps(design))
            (root / "results.json").write_text(json.dumps(results))
            subprocess.run(
                [sys.executable, str(ROOT / "scripts/scene_bodice_gallery.py"), temp], check=True
            )
            page = (root / "index.html").read_text()
            report = re.search(r"const report=(.*), design=report.design", page).group(1)
            self.assertNotIn("</script>", report)
            self.assertEqual(json.loads(report)["design"], design)
            for control in ("seed", "view", "pair", "errors", "prev", "next"):
                self.assertIn(f'id="{control}"', page)

    def test_rejects_invalid_pair_and_prediction(self):
        for key, value in (
            ("frame", "../escape.png"),
            ("upper", "../escape"),
            ("truth", [-1, 0, 0]),
            ("tops", [[0, 0]]),
            ("condition", "hidden"),
        ):
            with self.subTest(key=key):
                design, results = fixture()
                design["cases"]["loose-visible"][key] = value
                with self.assertRaises(ValueError):
                    gallery.validate(design, results)
        for key, value in (("scores", [0, float("nan"), 1]), ("pred", 3), ("best", -1)):
            with self.subTest(key=key):
                design, results = fixture()
                results["models"]["qwen"]["predictions"]["9017"]["loose-hidden"]["full"][
                    key
                ] = value
                with self.assertRaises(ValueError):
                    gallery.validate(design, results)


if __name__ == "__main__":
    unittest.main()
