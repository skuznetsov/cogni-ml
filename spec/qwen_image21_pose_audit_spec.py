"""Synthetic checks for orientation, damage, and counterfactual scoring."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import qwen_image21_pose_audit as audit  # noqa: E402


def scene(rotation):
    row = dict(
        key="test",
        source="source",
        identity=1,
        twin_of=None,
        split="test",
        rotation=rotation,
        a=dict(x=90, y=90, z=70),
        b=dict(x=100, y=95, z=70),
        dx=10,
        dy=5,
    )
    yy, xx = audit.coordinates(row)
    image = np.full((192, 192, 3), [178, 122, 83], dtype=float) / 255
    mask = np.zeros_like(image)
    marks = np.zeros_like(image)
    y, x = np.mgrid[-25:25, -35:35]
    geom = (x / 31) ** 2 + (y / 23) ** 2 <= 1
    hole = (x - 23) ** 2 + (y + 10) ** 2 < 3**2
    geom &= ~hole
    mask[yy, xx, 2] = geom
    image[yy[geom], xx[geom]] = [0.15, 0.25, 0.30]
    # Gold around the hole, with background in its center.
    rim = ((x - 23) ** 2 + (y + 10) ** 2 < 7**2) & geom
    image[yy[rim], xx[rim]] = np.array([230, 180, 90]) / 255
    for ch, (mx, my) in enumerate([(-8, -7), (5, -4), (-2, 8)]):
        region = (x - mx) ** 2 + (y - my) ** 2 <= 3**2
        marks[yy[region], xx[region], ch] = 1
        color = np.zeros(3)
        color[ch] = 1
        image[yy[region], xx[region]] = color
    stripe = (x >= -21) & (x < -19) & (y >= -13) & (y < 13)
    values = 0.5 + 0.2 * np.cos(np.pi * y[stripe] / 2)
    image[yy[stripe], xx[stripe]] = values[:, None]
    return row, image, mask, marks


@pytest.mark.parametrize("rotation", [0, 90])
def test_orientation_and_damage(rotation):
    row, raw, mask, marks = scene(rotation)
    source = np.full_like(raw, [178 / 255, 122 / 255, 83 / 255])
    good = audit.evaluate(source, raw, raw, raw, mask, marks, row)
    assert good["mark_hits"] == 3
    assert good["mark_extras"] == 0
    assert good["engraving_gain"] == pytest.approx(1)
    assert good["hole_iou"] == pytest.approx(1)
    assert good["background_mae"] == 0
    yy, xx = audit.coordinates(row)
    damaged = raw.copy()
    damaged[yy[12:38, 14:16], xx[12:38, 14:16]] = (
        1 - damaged[yy[12:38, 14:16], xx[12:38, 14:16]]
    )
    damaged[yy[15, 58], xx[15, 58]] = [0, 0, 0]
    damaged[0, 0] = 0
    bad = audit.evaluate(source, raw, raw, damaged, mask, marks, row)
    assert bad["engraving_gain"] == pytest.approx(-1)
    assert abs(bad["engraving_phase_rad"]) == pytest.approx(np.pi, abs=1e-6)
    assert bad["hole_iou"] < good["hole_iou"]
    assert bad["background_mae"] > 0
    assert not bad["engraving_pass"]


def test_counterfactual_response():
    rows = [
        dict(key="a", identity=1, twin_of=None, b={}, rotation=0),
        dict(key="b", identity=2, twin_of=1, b={}, rotation=0),
    ]

    def record(v):
        return dict(carrier_real=v, carrier_imag=0)

    cases = {
        "a": {k: record(1) for k in ("raw_b", "decoded_b", "direct")},
        "b": {k: record(-1) for k in ("raw_b", "decoded_b")},
    }
    cases["b"]["direct"] = record(1)
    response = audit.twin_responses(rows, cases, ("raw_b", "decoded_b", "direct"))
    assert response["a__b"]["raw_b"]["response_gain_raw"] == 1
    assert response["a__b"]["direct"]["response_gain_raw"] == 0
    assert response["a__b"]["direct"]["response_error_raw"] == 1
