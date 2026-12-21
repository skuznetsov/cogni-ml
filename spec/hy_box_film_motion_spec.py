"""Synthetic controls for component and background measurements."""

import cv2
import numpy as np

import hy_box_film_motion as motion


def test_background_corrects_camera_pan_without_removing_object_motion():
    rng = np.random.default_rng(17)
    gray = rng.integers(20, 220, (160, 240), dtype=np.uint8)
    base = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    frames = []
    for t in range(9):
        frame = cv2.warpAffine(
            base,
            np.float32([[1, 0, 2 * t], [0, 1, 0]]),
            (240, 160),
            borderMode=cv2.BORDER_REFLECT,
        )
        cv2.rectangle(frame, (30 + 5 * t, 45), (49 + 5 * t, 64), (0, 0, 255), -1)
        cv2.rectangle(frame, (135 + 2 * t, 95), (154 + 2 * t, 114), (255, 0, 0), -1)
        frames.append(frame)
    result = motion.measure(frames)
    assert result["invalid_background_links"] == 0
    np.testing.assert_allclose(result["background_end_dxdy"], [16, 0], atol=1)
    assert abs(result["summary"]["red"]["corrected_dx"] - 18) < 1
    assert abs(result["summary"]["blue"]["corrected_dx"]) < 1
    assert abs(result["summary"]["red"]["raw_dx"] - 30) < 1


def test_ambiguity_and_missing_background_are_reported():
    frame = np.zeros((100, 160, 3), np.uint8)
    cv2.rectangle(frame, (10, 10), (25, 25), (0, 0, 255), -1)
    cv2.rectangle(frame, (70, 10), (85, 25), (0, 0, 255), -1)
    _, found = motion.components(frame)
    assert motion.observation(found["red"])["ambiguous"]
    result = motion.measure([frame, frame])
    assert result["invalid_background_links"] == 1
    assert result["background_end_dxdy"] is None
    assert result["summary"]["red"]["corrected_dx"] is None
    assert result["summary"]["blue"]["visible"] == 0


def test_scene_change_does_not_claim_a_camera_transform():
    a = np.zeros((100, 160, 3), np.uint8)
    b = np.full_like(a, 180)
    masks, _ = motion.components(a)
    matrix, link = motion.background_link(a, b, masks, masks)
    assert matrix is None
    assert link["possible_scene_change"]


def test_large_cubes_and_rod_ignore_reflections_and_uniform_zoom():
    f = np.zeros((120, 200, 3), np.uint8)
    cv2.rectangle(f, (10, 20), (79, 99), (0, 0, 255), -1)
    cv2.rectangle(f, (120, 20), (189, 99), (255, 0, 0), -1)
    cv2.rectangle(f, (80, 58), (107, 63), (0, 0, 255), -1)
    enlarged = cv2.resize(f, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
    for scale, frame in enumerate((f, enlarged), 1):
        data = motion.measure([frame] * 3)["geometry"]["start"]
        assert data["gap"] == 40 * scale
        assert data["gap_over_width"] == 40 / 70
