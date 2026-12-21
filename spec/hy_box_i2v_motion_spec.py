"""Synthetic camera, object motion, and visibility controls."""

from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import hy_box_i2v_motion as motion


def scene():
    rng = np.random.default_rng(47)
    gray = rng.integers(25, 205, (240, 360), dtype=np.uint8)
    gray = cv2.GaussianBlur(gray, (3, 3), 0.6)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def render(base, t, movement=0, visible=True):
    scale = 1 + 0.012 * t
    matrix = np.float32([[scale, 0, 2 * t], [0, scale, -t]])
    frame = cv2.warpAffine(base, matrix, (360, 240), borderMode=cv2.BORDER_REFLECT)
    if visible:
        center = matrix @ np.array([150 + movement * t, 90, 1])
        x, y = np.round(center).astype(int)
        cv2.rectangle(frame, (x - 12, y - 12), (x + 12, y + 12), (0, 0, 255), -1)
    return frame


def test_camera_only_is_stationary_in_table_coordinates():
    base = scene()
    ref = render(base, 0)
    result = motion.measure(ref, (render(base, t) for t in range(12)))
    s = result["summary"]
    assert s["coverage"] >= 0.9
    assert s["screen_dx"] > 20
    assert abs(s["table_dx"]) < 2
    assert s["direction"] == "stationary"


def test_motion_and_wrong_direction_are_distinguished():
    base = scene()
    ref = render(base, 0)
    for speed, expected in ((3, "right"), (-3, "left")):
        result = motion.measure(
            ref, (render(base, t, speed) for t in range(12)), direction="right"
        )
        s = result["summary"]
        assert s["direction"] == expected
        assert s["direction_match"] == (expected == "right")
        assert abs(s["table_dx"] - speed * 8) < 2
        assert s["translation_consistent"] is True
        assert abs(s["width_end_over_start"] - 1) < 0.10


def test_growing_a_second_half_moves_the_center_but_fails_translation():
    base = scene()
    ref = render(base, 0)
    wide = ref.copy()
    cv2.rectangle(wide, (162, 78), (188, 102), (0, 0, 255), -1)
    result = motion.measure(
        ref, [ref] * 8 + [wide] * 8, (0, 0, 1, 1), direction="right"
    )
    s = result["summary"]
    assert s["direction_match"] is True
    assert abs(s["table_edge_dx"][0]) < 1
    assert s["table_edge_dx"][1] > 24
    assert s["width_end_over_start"] > 1.9
    assert s["translation_consistent"] is False


def test_missing_cube_and_unrelated_background_do_not_claim_motion():
    base = scene()
    ref = render(base, 0)
    frames = [render(base, t, visible=t < 3) for t in range(12)]
    s = motion.measure(ref, frames)["summary"]
    assert s["coverage"] < 0.65
    assert s["direction"] == "unavailable"
    assert s["table_dx"] is None
    reg = motion.TableRegistration(ref)
    H, info = reg.register(np.zeros_like(ref))
    assert H is None and not info["valid"]


def test_ambiguous_red_components_are_rejected():
    frame = render(scene(), 0)
    cv2.rectangle(frame, (240, 80), (264, 104), (0, 0, 255), -1)
    assert motion.cube(frame) is None


def test_partial_occlusion_size_gate():
    base = scene()
    ref = render(base, 0)
    partial = base.copy()
    cv2.rectangle(partial, (145, 85), (155, 95), (0, 0, 255), -1)
    result = motion.measure(ref, [partial] * 6)
    assert result["summary"]["rejected_size"] == 6
    assert result["summary"]["direction"] == "unavailable"


def test_jump_at_the_cut_is_separate_from_continued_motion():
    base = scene()
    ref = render(base, 0)
    jumped = render(base, 0, visible=False)
    cv2.rectangle(jumped, (179, 78), (203, 102), (0, 0, 255), -1)
    res = motion.measure(ref, [jumped] * 24, (0, 0, 1, 1))["summary"]
    assert res["direction"] == "stationary"
    assert abs(res["start_table_offset"][0] - 41) < 1 and abs(res["table_dx"]) < 1


def test_right_endpoint_can_hide_a_leftward_detour():
    base = scene()
    ref = render(base, 0)
    left, right = base.copy(), base.copy()
    for target, x in [(left, 110), (right, 190)]:
        cv2.rectangle(target, (x - 12, 78), (x + 12, 102), (0, 0, 255), -1)
    result = motion.measure(
        ref, [ref] * 8 + [left] * 8 + [right] * 8, (0, 0, 1, 1), "right"
    )
    s = result["summary"]
    assert s["direction_match"] and s["translation_consistent"]
    assert abs(s["max_backtrack_px"] - 40) < 1
    assert s["direct_translation"] is False
    rows = result["frames"]
    assert motion.backtrack(rows, "left") > 79
    assert motion.backtrack(rows[:8] + rows[-8:], "right") == 0
    for row in rows[8:12]:
        row["table_center"] = None
    assert motion.backtrack(rows, "right") is None
