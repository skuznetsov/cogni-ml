"""CPU controls for marked box diagnostics; no video or GPU required."""

from pathlib import Path
import sys

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from hy_box_marked_measure import compare_clips, measure_clip


def scene(color="red", mark="plus", dx=0, camera=0, bg_delta=0):
    rng = np.random.default_rng(813)
    texture = cv2.GaussianBlur(
        rng.normal(125, 35, (288, 512)).astype(np.float32), (3, 3), 0.8
    )
    gray = np.clip(texture + bg_delta, 0, 255).astype(np.uint8)
    im = np.repeat(gray[..., None], 3, axis=2)
    color_rgb = (205, 35, 20) if color == "red" else (25, 65, 210)
    top_rgb = (225, 70, 55) if color == "red" else (55, 95, 225)

    def polygon(points, rgb):
        p = np.array(points, np.int32) + [dx, 0]
        cv2.fillConvexPoly(im, p.astype(np.int32), rgb)

    polygon([(198, 115), (218, 80), (308, 85), (297, 120)], top_rgb)
    polygon([(297, 120), (308, 85), (306, 170), (295, 207)], color_rgb)
    polygon([(198, 115), (297, 120), (295, 207), (201, 201)], color_rgb)
    white = (195, 195, 195)
    if mark == "plus":
        cv2.rectangle(im, (238 + dx, 135), (255 + dx, 187), white, -1)
        cv2.rectangle(im, (219 + dx, 153), (275 + dx, 170), white, -1)
    elif mark == "ring":
        cv2.circle(im, (247 + dx, 161), 27, white, -1)
        cv2.circle(im, (247 + dx, 161), 14, color_rgb, -1)
    if camera:
        im = cv2.warpAffine(
            im,
            np.float32([[1, 0, camera], [0, 1, 0]]),
            (512, 288),
            borderMode=cv2.BORDER_REFLECT,
        )
    return im


def test_mark_identity_and_motion_separate_from_camera():
    red, blue = scene(), scene("blue", "ring")
    frames = [red, scene(dx=20, camera=7), scene(dx=40, camera=-5)]
    result = measure_clip(red, frames, "red", "plus", blue)
    assert result["summary"]["valid"] == 3
    assert result["summary"]["mark_counts"]["match"] == 3
    x = [r["table_xy"][0] for r in result["frames"]]
    assert np.array(x) - x[0] == pytest.approx([0, 20, 40], abs=1.5)
    assert all(r["edge_mae_px"] < 3 for r in result["frames"])


def test_wrong_missing_and_lost_color_do_not_abort():
    red, blue = scene(), scene("blue", "ring")
    result = measure_clip(
        red, [scene(mark="ring"), scene(mark="none"), blue, red], "red", "plus", blue
    )
    rows = result["frames"]
    assert rows[0]["mark_status"] == "other"
    assert rows[1]["mark_status"] == "missing"
    assert not rows[2]["valid"] and rows[2]["opposite_color_present"]
    assert rows[3]["mark_status"] == "match"
    with pytest.raises(ValueError, match="Source print"):
        measure_clip(red, [red], "red", "ring", blue)


def test_enclosed_prints_count_duplicate_marks_even_when_boxes_touch():
    from hy_box_marked_measure import enclosed_prints

    assert enclosed_prints(scene(mark="none")) == []
    assert len(enclosed_prints(scene("blue", "ring"))) == 1
    for gap in (0, 80):
        left = scene(dx=-55 - gap // 2)
        right = scene(dx=55 + gap // 2)
        left[:, 253:] = right[:, 253:]
        xy = enclosed_prints(left)
        assert len(xy) == 2
        assert xy[1][0] - xy[0][0] == pytest.approx(110 + gap, abs=1)


def test_paired_background_and_light_use_same_frames():
    red, blue = scene(), scene("blue", "ring")
    original = [red, scene(dx=20)]
    changed = [scene(bg_delta=15), scene(dx=30, bg_delta=15, camera=4)]
    a = measure_clip(red, original, "red", "plus", blue)
    b = measure_clip(red, changed, "red", "plus", blue)
    pairs = compare_clips(red, original, changed, a, b)
    assert pairs["paired_frames"] == 2
    row = pairs["frames"][1]
    assert row["relative_motion_delta"][0] == pytest.approx(10, abs=1.5)
    assert row["light_delta"]["near_background"] == pytest.approx(15, abs=1)
    assert row["light_delta"]["front"] == pytest.approx(0, abs=1)
    assert row["table_mae"] > 10


def test_fragment_and_registration_failure_abstain():
    red, blue = scene(), scene("blue", "ring")
    broken = red.copy()
    # A wide neutral cut splits the colored body into substantial pieces.
    broken[76:210, 260:270] = 125
    flat = np.full_like(red, 125)
    result = measure_clip(red, [broken, flat, red], "red", "plus", blue)
    assert not result["frames"][0]["valid"]
    assert not result["frames"][1]["valid"]
    assert result["frames"][2]["valid"]
    assert result["summary"]["coverage"] == pytest.approx(1 / 3)


def test_centered_print_score_reports_offset_and_rejects_shape_swap():
    from hy_box_marked_measure import centered_mark, _white, FRONT_MASK

    plus, ring = [_white(im) & FRONT_MASK for im in (scene(), scene("blue", "ring"))]
    target = centered_mark(np.roll(plus, 8, axis=1), plus, ring)
    assert target["match"] and target["iou"] == 1
    assert target["offset_xy"] == [8, 0]
    assert not centered_mark(np.roll(ring, 8, axis=1), plus, ring)["match"]
    assert centered_mark(np.roll(plus, 40, axis=1), plus, ring) is None
    assert centered_mark(np.zeros_like(plus), plus, ring) is None
