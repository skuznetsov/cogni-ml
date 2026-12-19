"""Synthetic controls for held-out pendant scoring."""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

SPEC = importlib.util.spec_from_file_location(
    "phase_score", Path(__file__).resolve().parents[1] / "scripts/qwen_image21_phase_score.py"
)
scorer = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(scorer)


def scene():
    b = np.full((192, 192, 3), 0.7)
    obj = np.zeros_like(b)
    marks = np.zeros_like(b)
    pose = dict(x=100, y=90)
    obj[70:110, 76:120, 2] = 1
    b[70:110, 76:120] = [0.15, 0.2, 0.22]
    for i in range(3):
        y = 75 + 10 * i
        b[y : y + 5, 100:105] = np.eye(3)[i] * 0.85
        marks[y : y + 5, 100:105, i] = 1
    for y in range(77, 103):
        b[y, 79:81] = 0.12 if y % 2 else 0.25
    return b, obj, marks, pose


def evaluate(candidate, fixture):
    b, obj, marks, pose = fixture
    return scorer.score(b, b, candidate, obj, marks, pose, 15, 0)


def test_reference_and_corruptions():
    fixture = scene()
    b = fixture[0]
    good = evaluate(b, fixture)
    assert good["passes"]["joint"]
    assert good["engraving_gain"] == 1
    assert all(c["iou"] == 1 for c in good["marks"]["per_color"].values())
    wrong = b.copy()
    wrong[75:80, 100:105] = [0, 0, 0.85]
    assert not evaluate(wrong, fixture)["passes"]["detail"]
    lost = b.copy()
    lost[85:90, 100:105] = [0.15, 0.2, 0.22]
    assert evaluate(lost, fixture)["marks"]["recall"] == 2 / 3
    assert not evaluate(lost, fixture)["passes"]["detail"]
    duplicate = b.copy()
    duplicate[140:145, 140:145] = [0.85, 0, 0]
    assert evaluate(duplicate, fixture)["marks"]["spurious_count"] == 1
    assert not evaluate(duplicate, fixture)["passes"]["detail"]


def test_blurred_stripe_rejected_even_when_detail_passes():
    fixture = scene()
    blurred = fixture[0].copy()
    blurred[77:103, 79:81] = blurred[77:103, 79:81].mean(axis=0)
    result = evaluate(blurred, fixture)
    assert result["passes"]["detail"]
    assert abs(result["engraving_gain"]) < 1e-10
    assert not result["passes"]["engraving"]
    assert not result["passes"]["joint"]


def test_run_skips_training_and_aliases_stale(tmp_path):
    b, obj, marks, pose = scene()
    png = tmp_path / "png" / "qwen"
    masks = tmp_path / "masks"
    oracle = tmp_path / "oracle"
    for path in (png, masks, oracle):
        path.mkdir(parents=True)
    (tmp_path / "rows.json").write_text(
        json.dumps(
            [
                dict(key="train", split="train"),
                dict(key="p01x", split="test", dx=15, dy=0, group="x", b=pose),
            ]
        )
    )

    def save(path, array):
        Image.fromarray(np.rint(array * 255).astype(np.uint8)).save(path)

    for path, array in (
        (png / "p01x_b.png", b),
        (png / "p01x_a.png", b),
        (oracle / "p01x_b.png", b),
        (masks / "p01x_b.png", obj),
        (masks / "p01x_marks.png", marks),
    ):
        save(path, array)
    result = scorer.run(tmp_path, "qwen", ["stale"])
    assert set(result["cases"]) == {"p01x"}
    assert result["groups"]["x"]["stale"]["passes"]["joint"] == 1
    assert result["pooled"]["b"]["n"] == 1
