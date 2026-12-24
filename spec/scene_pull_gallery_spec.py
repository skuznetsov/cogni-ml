"""Focused checks for the natural-bend gallery payload and relative assets."""

import json
import tempfile
from pathlib import Path
from unittest import TestCase

from scene_pivot_trace import digest
from scene_pull_gallery import hypothesis_gallery_data, write_hypothesis


class HypothesisGalleryTest(TestCase):
    def test_natural_bends_and_method_readouts_share_cases_seeds_and_relative_frames(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "graph-v71"
            graph68 = Path(tmp) / "graph-v68"
            graph69 = Path(tmp) / "graph-v69"
            graph70 = Path(tmp) / "graph-v70"
            for folder in (root, graph68, graph69, graph70):
                folder.mkdir()
                (folder / "index.html").write_text("previous view")
            (graph68 / "frames").mkdir()

            cases = {}
            for i in range(48):
                key = f"wrap-brick-{i:02d}-both"
                cases[key] = {
                    "frame": f"frames/{key}.png",
                    "split": "test",
                    "condition": "both",
                    "pair": f"wrap-brick-{i:02d}",
                    "cut": "wrap",
                    "background": "brick",
                    "truth": [2, -1, 0] if i == 0 else [2, 1, 0],
                    "drift": [float(i % 5), -7.0, 9.0],
                }
                (graph68 / cases[key]["frame"]).write_bytes(b"frame")
            (graph68 / "design.json").write_text(json.dumps({"cases": cases}))
            (graph69 / "design.json").write_text(json.dumps({"cases": {}}))
            (graph70 / "design.json").write_text(json.dumps({"cases": {}}))
            (graph70 / "results.json").write_text(json.dumps({"baseline": "v70"}))

            seeds = [9017, 35161, 52489]
            methods = [
                "high",
                "low",
                "multi",
                "fixed",
                "reverse_bank",
                "transfer",
                "anchored",
                "offset",
                "upper",
            ]
            models = {}
            diagnostics = {}
            for kind in ("qwen", "ideo"):
                models[kind] = {}
                diagnostics[kind] = {"folds": {}}
                for method in methods:
                    models[kind][method] = {
                        "predictions": {
                            str(seed): {
                                key: {"values": [1.0, -2.0, 3.0], "best": 1, "pred": -1}
                                for key in cases
                            }
                            for seed in seeds
                        }
                    }
                for seed in seeds:
                    diagnostics[kind]["folds"][str(seed)] = {
                        "selection": {
                            key: [v + 1 for v in case["drift"]] for key, case in cases.items()
                        },
                        "transfer_selection": {
                            key: [v - 1 for v in case["drift"]] for key, case in cases.items()
                        },
                    }
            (root / "results.json").write_text(
                json.dumps(
                    {
                        "seeds": seeds,
                        "levels": [-20.0, 0.0, 20.0],
                        "methods": methods,
                        "models": models,
                        "diagnostics": diagnostics,
                        "sources": {
                            folder.name: digest(folder / "design.json")
                            for folder in (graph68, graph69, graph70)
                        },
                        "baseline": digest(graph70 / "results.json"),
                    }
                )
            )

            payload = hypothesis_gallery_data(root, graph68, graph69, graph70)
            self.assertEqual(len(payload["cases"]), 48)
            self.assertEqual(payload["seeds"], [str(seed) for seed in seeds])
            self.assertEqual(payload["selection_methods"], ["multi", "transfer"])
            self.assertEqual(payload["cases"][0]["free"], 1)
            self.assertEqual(payload["cases"][0]["drift"], [0.0, -7.0, 9.0])
            self.assertEqual(
                payload["cases"][0]["selections"]["qwen"]["multi"]["9017"], [1.0, -6.0, 10.0]
            )
            self.assertEqual(payload["cases"][0]["estimates"]["ideo"]["upper"]["52489"]["best"], 1)
            self.assertTrue(payload["cases"][0]["frame"].startswith("../graph-v68/frames/"))
            self.assertEqual(payload["summary"]["qwen"]["multi"], 1.0)
            self.assertEqual(payload["summary"]["qwen"]["transfer"], 1.0)

            write_hypothesis(root, graph68, graph69, graph70)
            html = (root / "index.html").read_text()
            self.assertIn("Natural bend selected from the bank", html)
            self.assertIn("Signed pull readout", html)
            self.assertIn("../graph-v68/frames/wrap-brick-00-both.png", html)


if __name__ == "__main__":
    import unittest

    unittest.main()
