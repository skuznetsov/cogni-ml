"""Falsifiers for aperture scoring and matched background controls."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import qwen_image21_aperture_score as lab  # noqa: E402


def image(values):
    return np.repeat(np.asarray(values, dtype=np.uint8)[..., None], 4, axis=-1)


def test_bright_patch_fails_despite_zero_mean_bias():
    target = image([[100] * 20])
    pred = target.copy()
    pred[0, 0, :3] = 140
    pred[0, 1, :3] = 60
    mask = np.ones((1, 20), bool)
    stat = lab.aperture_error(pred, target, mask)
    assert stat["bias"] == 0
    assert stat["bright_fraction"] == 0.05
    assert stat["passes"]
    pred[0, 2, :3] = 140
    pred[0, 3, :3] = 60
    stat = lab.aperture_error(pred, target, mask)
    assert stat["mae"] == 8
    assert stat["bias"] == 0
    assert stat["bright_fraction"] == 0.1
    assert not stat["passes"]


def test_aperture_mae_cannot_cancel_color_errors():
    target = image([[100]])
    pred = target.copy()
    pred[0, 0, :3] = [130, 70, 100]
    stat = lab.aperture_error(pred, target, np.ones((1, 1), bool))
    assert stat["bias"] == 0
    assert stat["mae"] == 20
    assert not stat["passes"]


def test_change_requires_matched_native_contrast():
    dark = image([[40, 50, 200]])
    light = image([[100, 110, 0]])
    mask = np.array([[True, True, False]])
    assert lab.aperture_change(dark, light, dark, light, mask) == {
        "reference": 60,
        "response": 60,
        "gain": 1,
    }
    assert lab.aperture_change(dark, dark, dark, light, mask)["gain"] == 0
    assert lab.aperture_change(light, dark, dark, light, mask)["gain"] == -1
    with pytest.raises(ValueError, match="Weak"):
        lab.aperture_change(dark, light, dark, dark, mask)
    with pytest.raises(ValueError, match="Empty"):
        lab.aperture_change(dark, light, dark, light, ~np.ones_like(mask))


def test_rows_require_distinct_matched_triples(tmp_path):
    import itertools

    rows = [
        dict(key=f"h{i:02d}", dx=dx, dy=dy, background=bg)
        for i, (dx, dy, bg) in enumerate(
            itertools.product((-48, -80), (-32, 32), lab.BACKGROUNDS)
        )
    ]
    (tmp_path / "data").mkdir()
    path = tmp_path / "data/rows.json"
    path.write_text(json.dumps(rows))
    assert lab.test_rows(tmp_path) == rows
    rows[1]["dy"] *= -1
    path.write_text(json.dumps(rows))
    with pytest.raises(ValueError, match="triple"):
        lab.test_rows(tmp_path)
