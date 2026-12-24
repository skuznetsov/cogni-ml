"""Focused contract checks for the static forward joint gallery."""

import base64
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest import TestCase

from scene_drape_fixtures import pull
from scene_forward_gallery import gallery_data


METHODS = [
    "forward",
    "plain",
    "uncrossed",
    "endpoint",
    "inverse",
    "anchored",
    "offset",
    "upper",
    "multi",
]
SEEDS = [9017, 35161, 52489]
DRIFT_AXIS = list(range(-20, 21, 2))
PULL_AXIS = list(range(-36, 37))


def fixture(root):
    forward = root / "graph-v72"
    world = root / "graph-v68"
    (world / "frames").mkdir(parents=True)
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
            "truth": [-1, 1, 2] if i == 0 else [0, 1, 2],
            "drift": [6.0, -8.0, 10.0],
        }
        (world / cases[key]["frame"]).write_bytes(b"mock frame")
    (world / "design.json").write_text(json.dumps({"cases": cases}))

    models = {kind: {} for kind in ("qwen", "ideo")}
    diagnostics = {kind: {"folds": {}} for kind in ("qwen", "ideo")}
    for kind in models:
        for method_index, method in enumerate(METHODS):
            models[kind][method] = {
                "predictions": {
                    str(seed): {
                        key: {"values": [2.0, -1.0, 3.0], "best": 1, "pred": -1} for key in cases
                    }
                    for seed in SEEDS
                },
                "metrics": {
                    "noisy": {
                        "both": {
                            "all": {"sign": 120 + method_index, "n": 324},
                            "forced": 35 + method_index,
                        }
                    }
                },
            }
        for seed in SEEDS:
            fold_cases = {}
            for key in cases:
                mass = []
                for point in range(3):
                    grid = [[0.0] * len(PULL_AXIS) for _ in DRIFT_AXIS]
                    grid[10 + point][36 + point] = 1.0
                    mass.append(grid)
                fold_cases[key] = {"mass": mass, "drift": [1.0, 2.0, 3.0]}
            diagnostics[kind]["folds"][str(seed)] = {"cases": fold_cases}

    forward.mkdir()
    (forward / "results.json").write_text(
        json.dumps(
            {
                "methods": METHODS,
                "seeds": SEEDS,
                "axes": {"drift": DRIFT_AXIS, "pull": PULL_AXIS},
                "models": models,
                "diagnostics": diagnostics,
            }
        )
    )
    return forward, world


class ForwardGalleryTest(TestCase):
    def test_joint_payload_preserves_truth_means_methods_and_relative_assets(self):
        with tempfile.TemporaryDirectory() as tmp:
            forward, world = fixture(Path(tmp))
            payload = gallery_data(forward, world)

            self.assertEqual(len(payload["cases"]), 48)
            self.assertEqual(payload["seeds"], [str(seed) for seed in SEEDS])
            self.assertEqual(payload["methods"][:2], ["forward", "multi"])
            self.assertIn("inverse", payload["methods"])
            case = payload["cases"][0]
            self.assertEqual(case["frame"], "../graph-v68/frames/wrap-brick-00-both.png")
            self.assertEqual(case["free"], 0)
            self.assertEqual(
                case["pull"],
                [
                    float(value)
                    for value in pull(
                        json.loads((world / "design.json").read_text())["cases"][case["key"]]
                    ).tolist()
                ],
            )
            self.assertEqual(case["joints"]["qwen"]["9017"]["mass"][1]["mean"], [2.0, 1.0])
            self.assertEqual(case["joints"]["qwen"]["9017"]["drift"], [1.0, 2.0, 3.0])
            self.assertEqual(
                payload["summary"]["ideo"]["inverse"], {"sign": 124, "n": 324, "forced": 39}
            )
            density = base64.b64decode(case["joints"]["qwen"]["9017"]["mass"][1]["density"])
            self.assertEqual(len(density), len(DRIFT_AXIS) * len(PULL_AXIS))

    def test_cli_writes_static_html_under_forward_folder(self):
        with tempfile.TemporaryDirectory() as tmp:
            forward, world = fixture(Path(tmp))
            script = Path(__file__).parents[1] / "scripts" / "scene_forward_gallery.py"
            env = os.environ.copy()
            env["PYTHONPATH"] = str(script.parent) + os.pathsep + env.get("PYTHONPATH", "")
            subprocess.run(
                [sys.executable, str(script), str(forward), str(world)],
                check=True,
                capture_output=True,
                text=True,
                env=env,
            )
            html = (forward / "index.html").read_text()
            self.assertIn('<html lang="en">', html)
            self.assertIn("Joint posterior for bend and pull", html)
            self.assertIn("Signed pull by method", html)
            self.assertIn("../graph-v68/frames/wrap-brick-00-both.png", html)
            self.assertIn("Inverse regressor", html)


if __name__ == "__main__":
    import unittest

    unittest.main()
