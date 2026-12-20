"""Synthetic integrity checks and frozen-file coverage checks."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import qwen_image21_phase_integrity as audit
from qwen_image21_phase_score import score


def scene():
    pose = dict(x=100, y=90)
    row = dict(key="p01x", split="test", dx=10, dy=0, a=pose, b=pose)
    image = np.full((192, 192, 3), 0.7)
    obj = np.zeros_like(image)
    x, y = 123, 80
    obj[y - 6 : y + 7, x - 6 : x + 7, 2] = 1
    obj[y - 3 : y + 4, x - 3 : x + 4, 2] = 0
    image[obj[..., 2] > 0] = [1, 0.8, 0.1]
    marks = np.zeros_like(image)
    for i in range(3):
        yy = 95 + 10 * i
        image[yy : yy + 4, 100:104] = np.eye(3)[i] * 0.85
        marks[yy : yy + 4, 100:104, i] = 1
    return image, obj, marks, row


def test_geometry_visibility_and_legacy():
    im, obj, marks, row = scene()
    result = audit.integrity(im, im, im, im, obj, marks, row, np.ones(im.shape[:2]))
    assert result["legacy"] == score(im, im, im, obj, marks, row["b"], 10, 0)
    assert result["topology"]["pass_"]
    assert result["topology"]["true_area"] == 49
    assert result["topology"]["iou"] == 1
    assert result["visibility"]["alpha_min"] == 1
    assert result["visibility"]["background_source_mae"] == 0
    bad = im.copy()
    bad[77:84, 120:127] = [1, 0.8, 0.1]
    bad[0:10, 0:10] = 0
    result = audit.integrity(im, im, im, bad, obj, marks, row, np.zeros(im.shape[:2]))
    assert not result["topology"]["pass_"]
    assert result["topology"]["iou"] == 0
    assert result["visibility"]["alpha_low"] == 1
    assert result["visibility"]["background_source_mae"] > 0


def test_complete_arms_and_keys_required(tmp_path):
    im, obj, marks, row = scene()
    for folder in ("png/qwen", "oracle", "masks", "pred"):
        (tmp_path / folder).mkdir(parents=True)
    (tmp_path / "rows.json").write_text(json.dumps([row]))

    def save(name, array):
        Image.fromarray(np.rint(array * 255).astype(np.uint8)).save(tmp_path / name)

    for name, array in (
        ("png/qwen/p01x_a.png", im),
        ("png/qwen/p01x_b.png", im),
        ("oracle/p01x_b.png", im),
        ("masks/p01x_b.png", obj),
        ("masks/p01x_marks.png", marks),
        ("pred/p01x_one.png", im),
    ):
        save(name, array)
    out = audit.run(tmp_path, "qwen", tmp_path / "pred", ["one"], ["p01x"])
    assert out["pooled"]["one"]["n"] == 1
    assert out["pooled"]["one"]["topology"]["iou"]["mean"] == 1
    with pytest.raises(FileNotFoundError):
        audit.run(tmp_path, "qwen", tmp_path / "pred", ["one", "missing"])
    with pytest.raises(ValueError):
        audit.run(tmp_path, "qwen", tmp_path / "pred", ["one"], ["absent"])
    with pytest.raises(ValueError):
        audit.run(tmp_path, "qwen", tmp_path / "pred", ["one", "one"])


def test_rotation_is_not_silently_scored_as_translation(tmp_path):
    _, _, _, row = scene()
    (tmp_path / "rows.json").write_text(json.dumps([dict(row, rotation=90)]))
    with pytest.raises(ValueError, match="integer translation"):
        audit.run(tmp_path, "qwen", tmp_path, ["one"])


def test_visibility_cutoff_and_static_halo():
    im, obj, marks, row = scene()
    alpha = np.ones(im.shape[:2])
    alpha[80, 120] = 240 / 255
    candidate = im.copy()
    candidate[5, 5] += 5 / 255
    candidate[80, 106] = 0  # Within the old silhouette's halo.
    a = audit.integrity(im, im, im, candidate, obj, marks, row, alpha)
    assert a["visibility"]["background_gt5"] == 0
    assert a["opaque"] and a["visibility"]["sub240"] == 0
    alpha[80, 120] = 239 / 255
    b = audit.integrity(im, im, im, candidate, obj, marks, row, alpha)
    assert not b["opaque"] and not b["combined"]
    assert b["visibility"]["sub240"] == 1
