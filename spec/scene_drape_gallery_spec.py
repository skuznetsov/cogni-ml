"""Offline contract checks for the drape gallery."""

import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import scene_drape_gallery as gallery

ROOT = Path(__file__).resolve().parents[1]
SHA = "a" * 64


def fixture():
    cases = {}
    images = {}
    for pair, truth in (("partial", [-1, 0, 2]), ("complete", [1, 0, 2])):
        for condition in gallery.CONDITIONS:
            image_id = pair + "-" + condition
            images[image_id] = SHA
            tops = [[96.0, 118.0], [240.0, 118.0], [400.0, 118.0]]
            if condition in ("roll", "both"):
                tops[0] = [97.2, 179.5]
            cases[image_id] = dict(
                frame=f"frames/{image_id}.png",
                upper=image_id,
                cut="wrap",
                background="brick",
                split="test",
                condition=condition,
                truth=truth,
                tops=tops,
                pair=pair,
            )
    archive_id = "partial-sway-archive"
    cases["partial-sway"].update(frame=f"frames/{archive_id}.png", upper=archive_id)
    archived = {archive_id: [".", "archive-digest"]}
    train_id = "train-only"
    cases[train_id] = dict(
        frame="not-a-gallery-input",
        upper="../ignored-training-image",
        cut="halter",
        background="wood",
        split="train",
        condition="visible",
        truth=[0, -1, 2],
        tops=[],
        pair="train-only",
    )

    def measurement(pred, best, scores=(0.8, 0.2, 0.1)):
        return dict(pred=pred, best=best, scores=list(scores), ignored="extra")

    predictions = {
        "9017": {
            "partial-hidden": {
                "baseline": measurement(0, 0),
                "relative": measurement(1, 1),
                "absolute": measurement(-1, 1),
            },
            "complete-hidden": {
                "baseline": measurement(-1, 2),
                "relative": measurement(2, 1),
            },
            "partial-sway": {"baseline": measurement(-1, 2)},
        },
        "clean": {
            "partial-hidden": {"relative": measurement(0, 0)},
        },
    }
    results = dict(
        seeds=[9017, 35161, 52489],
        models={
            "qwen": dict(predictions=predictions, ignored="extra"),
            "ideo": dict(predictions={}),
        },
        ignored="extra",
    )
    return dict(cases=cases, images=images, archived=archived), results


class DrapeGalleryTest(unittest.TestCase):
    def test_eligibility_keeps_complete_test_pairs_and_excludes_training(self):
        design, results = fixture()
        gallery.validate(design, results)
        pairs = gallery.eligible_pairs(design)
        self.assertEqual([pair["id"] for pair in pairs], ["partial", "complete"])
        self.assertTrue(all(set(pair["cases"]) == set(gallery.CONDITIONS) for pair in pairs))
        self.assertNotIn("train-only", {pair["id"] for pair in pairs})
        self.assertNotIn("train-only", gallery.test_design(design)["cases"])
        self.assertNotEqual(
            design["cases"]["partial-hidden"]["tops"],
            design["cases"]["partial-roll"]["tops"],
        )

        del design["cases"]["complete-roll"]
        with self.assertRaisesRegex(ValueError, "incomplete test pair"):
            gallery.validate(design, results)

    def test_summary_separates_partial_complete_forced_readout_and_abstain(self):
        design, results = fixture()
        gallery.validate(design, results)
        sums = gallery.summarize(design, results)

        self.assertEqual(
            sums["qwen"]["9017"]["baseline"]["hidden"],
            dict(
                partial=1,
                complete=1,
                forced_correct=1,
                readout_correct=1,
                false_positive=0,
                abstain=1,
                missing=0,
            ),
        )
        self.assertEqual(
            sums["qwen"]["9017"]["relative"]["hidden"],
            dict(
                partial=1,
                complete=1,
                forced_correct=0,
                readout_correct=0,
                false_positive=1,
                abstain=0,
                missing=0,
            ),
        )
        self.assertEqual(
            sums["qwen"]["9017"]["absolute"]["hidden"],
            dict(
                partial=1,
                complete=1,
                forced_correct=0,
                readout_correct=0,
                false_positive=0,
                abstain=1,
                missing=1,
            ),
        )
        self.assertEqual(
            sums["qwen"]["9017"]["baseline"]["sway"],
            dict(
                partial=1,
                complete=1,
                forced_correct=0,
                readout_correct=0,
                false_positive=0,
                abstain=1,
                missing=1,
            ),
        )
        self.assertEqual(sums["ideo"]["clean"]["relative"]["hidden"]["missing"], 2)
        self.assertEqual(sums["qwen"]["clean"]["relative"]["hidden"]["missing"], 1)
        self.assertIsNone(gallery.loose_top([0, 1, 2]))
        self.assertEqual(gallery.loose_top([-1, 0, 2]), 0)

    def test_cli_embeds_only_test_rows_and_all_six_conditions_offline(self):
        design, results = fixture()
        for condition in gallery.CONDITIONS:
            design["cases"]["partial-" + condition]["background"] = "</script><b>brick"
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "design.json").write_text(json.dumps(design))
            (root / "results.json").write_text(json.dumps(results))
            subprocess.run(
                [sys.executable, str(ROOT / "scripts/scene_drape_gallery.py"), temp],
                check=True,
                env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
            )
            page = (root / "index.html").read_text()
            report_text = re.search(r"const report=(.*), design=report.design", page).group(1)
            self.assertNotIn("</script>", report_text)
            report = json.loads(report_text)
            self.assertNotIn("train-only", report["design"]["cases"])
            self.assertEqual([pair["id"] for pair in report["pairs"]], ["partial", "complete"])
            for control in (
                "seed",
                "conditionA",
                "conditionB",
                "methodA",
                "methodB",
                "pair",
                "errors",
                "prev",
                "next",
            ):
                self.assertIn(f'id="{control}"', page)
            for condition in gallery.CONDITIONS:
                self.assertIn(condition, page)
            self.assertIn('viewBox="0 0 512 256"', page)
            self.assertIn("24 samples per projected anchor", page)
            self.assertIn("smallest magnitude of estimated signed attachment pull", page)
            self.assertIn("methodLabel={baseline:", page)
            self.assertIn('conditionB="both"', page)
            self.assertIn(
                "pairs.find(pair=>design.cases[pair.cases.hidden].truth.includes(-1))", page
            )
            self.assertIn("new Option(methodLabel[method],method", page)
            self.assertNotRegex(page, r'<script\s+src=["\']https?://')
            self.assertNotRegex(page, r'(?:src|href)=["\']https?://')

    def test_rejects_unsafe_paths_and_invalid_measurements(self):
        for field, value in (
            ("frame", "frames/../escape.png"),
            ("upper", "../escape"),
            ("truth", [-1, 0, 0]),
            ("tops", [[96.0, 118.0]]),
            ("condition", "unknown"),
        ):
            with self.subTest(field=field):
                design, results = fixture()
                design["cases"]["partial-hidden"][field] = value
                with self.assertRaises(ValueError):
                    gallery.validate(design, results)

        for field, value in (
            ("scores", [0.8, float("nan"), 0.2]),
            ("pred", -2),
            ("best", -1),
        ):
            with self.subTest(field=field):
                design, results = fixture()
                results["models"]["qwen"]["predictions"]["9017"]["partial-hidden"]["baseline"][
                    field
                ] = value
                with self.assertRaises(ValueError):
                    gallery.validate(design, results)

        design, results = fixture()
        results["models"]["qwen"]["predictions"]["9017"]["partial-hidden"]["unexpected"] = {
            "pred": 0
        }
        gallery.validate(design, results)


if __name__ == "__main__":
    unittest.main()
