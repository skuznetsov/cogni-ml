"""Tests for background stability measurements."""

import numpy as np
from scipy import ndimage

from qwen_image21_phase_background import measure, regions, summarize
from qwen_image21_marked_score import expand


def image():
    return np.zeros((32, 32, 3), dtype=float)


def test_regions_exclude_both_positions_and_match_legacy():
    source, target = image(), image()
    source[12:16, 8:12, 2] = 1
    target[12:16, 11:15, 2] = 1
    masks = regions(target, 3, 0)
    assert not masks["stationary"][12:16, 8:15].any()
    assert masks["near"][11, 8]
    assert masks["far"][0, 31]
    assert np.array_equal(masks["near"] | masks["far"], masks["stationary"])
    shifted = ndimage.shift(target[..., 2], (0, -3), order=0, mode="constant") > 0.01
    assert np.array_equal(masks["legacy"], ~expand((target[..., 2] > 0.01) | shifted))


def test_small_defect_is_not_hidden_by_global_mean():
    reference, candidate = image(), image()
    candidate[10:15, 10:15, :] = 1
    m = measure(candidate, reference, np.ones((32, 32), bool))
    assert m["rgb_mae"] < 0.03
    assert m["worst_local_rgb_mae"] == 1
    assert m["max_channel_error_bytes"] == 255
    assert m["large_error_pct"] > 2
    assert m["exact_pct"] < 98


def test_byte_tolerance_and_empty_masks():
    reference, candidate = image(), image()
    candidate[0, 0, 0] = 8 / 255
    candidate[0, 1, 0] = 9 / 255
    candidate[0, 2, 0] = 33 / 255
    mask = np.zeros((32, 32), bool)
    mask[0, :3] = True
    m = measure(candidate, reference, mask)
    assert m["exact_pct"] == 0
    assert np.isclose(m["within_tolerance_pct"], 100 / 3)
    assert np.isclose(m["large_error_pct"], 100 / 3)
    assert m["worst_local_rgb_mae"] is None
    assert measure(candidate, reference, mask & False) is None


def test_summary_retains_worst_case():
    mask = np.ones((32, 32), bool)
    a = measure(image(), image(), mask)
    b = measure(image() + 1, image(), mask)
    cases = [
        {
            r: {"source_raw": v, "source_roundtrip": v, "target_roundtrip": v}
            for r in ("stationary", "near", "far", "legacy")
        }
        for v in (a, b)
    ]
    result = summarize(cases)["regions"]["near"]["source_raw"]
    assert result["rgb_mae"] == 0.5
    assert result["worst_local_rgb_mae"] == 1
