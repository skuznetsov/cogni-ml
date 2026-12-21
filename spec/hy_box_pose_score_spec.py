"""Run with PYTHONPATH=scripts python3 -m pytest spec/hy_box_pose_score_spec.py."""

import unittest

import cv2
import numpy as np

from hy_box_panel import JOINTS, render
from hy_box_pose_score import (
    decoded_pin_matches,
    pin_audit,
    pin_candidates,
    rim_boxes,
    score_case,
)
from hy_box_score import measure
from hy_box_track import track


def shifted_contact(image, a_dx, b_dx):
    """Move complete plates, including pins, over a reconstructed background."""
    frame = image.copy()
    frame[150:355] = np.tile(image[355:406], (5, 1, 1))[:205]
    for x, dx in ((96, a_dx), (256, b_dx)):
        frame[176:336, x + dx : x + dx + 160] = image[176:336, x : x + 160]
        frame[166:176, x + dx : x + dx + 160] = image[166:176, x : x + 160]
    return frame


class PoseScoreSpec(unittest.TestCase):
    def test_neutral_all_joints(self):
        for joint in JOINTS:
            image = render(0, joint)
            result = score_case(image, image, joint, 0)
            self.assertTrue(result["passed"])
            self.assertEqual(result["pin"]["a_state"], "stationary")
            self.assertEqual(len(pin_candidates(image)), 2)

    def test_visible_shift_and_stationary_pin(self):
        image = render(0, "contact")
        moved = shifted_contact(image, -32, 0)
        result = score_case(image, moved, "contact", -32)
        self.assertTrue(result["a_geometry_ok"])
        self.assertTrue(result["b_expected"])
        self.assertEqual(result["pin"]["a_state"], "visible_at_moved_plate")
        self.assertTrue(result["passed"])
        # Repaint the old pin while leaving the moved pin visible.
        from hy_box_panel import _pin

        _pin(moved, 224, 176)
        result = score_case(image, moved, "contact", -32)
        self.assertEqual(result["pin"]["a_state"], "ambiguous_old_site")
        self.assertFalse(result["passed"])

    def test_large_shift_and_push(self):
        image = render(0, "contact")
        result = score_case(image, shifted_contact(image, -80, 0), "contact", -80)
        self.assertTrue(result["passed"])
        result = score_case(image, shifted_contact(image, 64, 64), "rigid", 64)
        self.assertTrue(result["a_geometry_ok"])
        self.assertTrue(result["b_expected"])
        self.assertEqual(result["pin"]["a_state"], "ambiguous_identity")

    def test_decoded_template_requires_structure_and_tracks_shift(self):
        image = cv2.GaussianBlur(render(0, "contact"), (0, 0), 1.2)
        moved = shifted_contact(image, -32, 0)
        matches, evidence = decoded_pin_matches(image, moved)
        self.assertTrue(evidence["qualified"])
        self.assertTrue(
            any(abs(p["x"] - 192) <= 2 and abs(p["y"] - 176) <= 2 for p in matches)
        )
        erased = image.copy()
        erased[163:190, 210:239] = 110
        matches, evidence = decoded_pin_matches(erased, moved)
        self.assertFalse(evidence["qualified"])
        self.assertEqual(matches, [])

    def test_decoded_template_does_not_invent_missing_pin(self):
        image = cv2.GaussianBlur(render(0, "contact"), (0, 0), 1.2)
        erased = image.copy()
        erased[163:190, 210:239] = 110
        matches, evidence = decoded_pin_matches(image, erased)
        self.assertTrue(evidence["qualified"])
        self.assertFalse(
            any(abs(p["x"] - 224) <= 2 and abs(p["y"] - 176) <= 2 for p in matches)
        )

    def test_collision_does_not_identify_b_pin_as_a(self):
        image = render(0, "contact")
        # Use observed plate motion to test identity ambiguity even if the
        # fastener itself has remained at B's original site.
        frame = shifted_contact(image, 64, 0)
        paired = measure(track(image, frame), 64, 64)
        paired["stable"] = True
        paired["tracks"]["grip"] = [64, 0, 1]
        paired["tracks"]["a"] = [64, 0, 1]
        audit = pin_audit(image, frame, paired)
        self.assertEqual(audit["a_state"], "ambiguous_identity")

    def test_stretch_is_not_rigid_translation(self):
        image = render(0, "contact")
        stretched = image.copy()
        # v40-style widening with the left edge anchored.
        stretched[176:336, 96:296] = cv2.resize(image[176:336, 96:256], (200, 160))
        old, new = rim_boxes(image, stretched)
        self.assertGreater(new["a"][2] - old["a"][2], 20)
        self.assertFalse(score_case(image, stretched, "contact", 0)["a_shape"])

    def test_missing_b_is_not_expected(self):
        image = render(0, "contact")
        frame = image.copy()
        frame[166:336, 256:416] = 100
        result = score_case(image, frame, "contact", 0)
        self.assertFalse(result["b_expected"])
        self.assertEqual(result["b_state"], "untracked_or_overwritten")


def test_incomplete_panels_never_look_like_a_smaller_gallery(tmp_path):
    import pytest
    from hy_box_pose_score import panel_size

    for i in range(3):
        for j in range(4):
            (tmp_path / f"{i}-{j}.png").touch()
    assert panel_size(tmp_path) == 3
    (tmp_path / "3-0.png").touch()
    with pytest.raises(ValueError):
        panel_size(tmp_path)


def test_ring_response_locates_visible_pins_without_a_command():
    from hy_box_pose_score import ring_peaks

    for dx in (0, -32, -80, 64):
        image = render(0, "contact", actuator="a", dx=dx)
        peaks = ring_peaks(image)
        assert len(peaks) == (1 if dx == 64 else 2)
        for x in {224 + dx, 288}:
            assert any(abs(p["x"] - x) <= 2 and abs(p["y"] - 176) <= 2 for p in peaks)
    blank = np.full_like(image, 80)
    blank[173:181, 155:291] = 180
    assert not ring_peaks(blank)
