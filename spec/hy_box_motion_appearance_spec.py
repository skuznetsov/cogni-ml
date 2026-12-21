"""CPU controls for paired motion, appearance, and background measurements."""

from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from hy_box_motion_appearance import FRAMES, motion_metrics, pair_metrics, valid_indices


def clip(speed=0, color=(0, 0, 220), background=60):
    frames, masks, centers, positions, bounds = [], [], [], [], []
    for i in range(FRAMES):
        x, y = 80 + round(i * speed), 90
        image = np.full((180, 320, 3), background, np.uint8)
        mask = np.zeros(image.shape[:2], np.uint8)
        image[y - 12 : y + 12, x - 12 : x + 12] = color
        mask[y - 12 : y + 12, x - 12 : x + 12] = 1
        frames.append(image)
        masks.append(mask)
        centers.append([x, y])
        positions.append([x, y])
        bounds.append([x - 12, y - 12, 24, 24])
    return dict(
        frames=frames, masks=masks, centers=centers, positions=positions, bounds=bounds
    )


def test_translation_separates_motion_from_aligned_appearance():
    a, b = clip(0), clip(1)
    result = pair_metrics(a, b)
    assert result["motion"]["endpoint_error_px"] > 100
    assert result["motion"]["velocity_rmse_px_frame"] == pytest.approx(1)
    assert result["appearance"]["aligned_mask_iou"] == pytest.approx(1)
    assert result["appearance"]["color_mae"] == pytest.approx(0)
    assert result["background_mae"] == pytest.approx(0)
    assert result["background_fraction_over_10"] == 0


def test_color_and_background_are_measured_separately():
    a, b = clip(), clip(color=(0, 0, 180), background=80)
    result = pair_metrics(a, b)
    assert result["motion"]["position_rmse_px"] == 0
    assert result["appearance"]["color_mae"] > 0
    assert result["background_mae"] == pytest.approx(20)
    assert result["background_fraction_over_10"] == 1


def test_missing_tracking_and_endpoints_fail_closed():
    a, b = clip(), clip()
    b["positions"][:4] = [None] * 4
    with pytest.raises(ValueError, match="coverage"):
        valid_indices(a, b)
    b = clip()
    b["positions"][20:60] = [None] * 40
    with pytest.raises(ValueError, match="coverage"):
        valid_indices(a, b)


def test_sparse_bins_are_rejected():
    a, b = clip(), clip()
    b["positions"][0] = b["positions"][1] = None
    valid = np.array([p is not None for p in b["positions"]])
    with pytest.raises(ValueError, match="endpoint"):
        motion_metrics(a, b, valid)


def test_horizontal_displacement_and_signed_half_second_velocity():
    from hy_box_motion_appearance import horizontal_metrics

    a, b = clip(0), clip(1)
    result = horizontal_metrics(a, b, valid_indices(a, b))
    assert result["position_samples"] == 120
    assert result["velocity_samples"] == 108
    assert result["signed_velocity_rmse_px_s"] == pytest.approx(24)


def test_second_cube_is_rejected_without_rejecting_small_reflections():
    from hy_box_motion_appearance import single_cube

    assert single_cube([{"area": 12000}, {"area": 80}])
    assert not single_cube([{"area": 12000}, {"area": 4000}])
    assert not single_cube([])


def test_table_registration_distinguishes_translation_from_repainting():
    from hy_box_motion_appearance import table_frame

    ref = np.random.default_rng(123).integers(0, 200, (180, 320, 3), dtype=np.uint8)
    shift = np.eye(3)
    shift[0, 2] = 7
    moved = np.roll(ref, 7, axis=1)
    # Paint different colors inside the two excluded object footprints.
    ref[78:102, 68:92] = 255
    moved[78:102, 170:194] = 0
    args = (68, 78, 24, 24), (170, 78, 24, 24), np.eye(3), shift
    result = table_frame(ref, moved, *args)
    assert result["screen_mae"] > 30
    assert result["registered_mae"] == 0
    assert result["grid_shift_px"] == pytest.approx(7)
    repainted = table_frame(ref, moved + 20, *args)
    assert repainted["registered_mae"] == 20
    assert repainted["registered_fraction_over_10"] == 1


def test_table_comparison_requires_overlap():
    from hy_box_motion_appearance import table_frame

    ref = np.full((180, 320, 3), 100, dtype=np.uint8)
    shift = np.eye(3)
    shift[0, 2] = 300
    with pytest.raises(ValueError, match="support"):
        table_frame(ref, ref, (60, 70, 30, 30), (60, 70, 30, 30), np.eye(3), shift)
