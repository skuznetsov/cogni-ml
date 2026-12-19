import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from qwen_image21_phase_probe import masks, paste, translate


def test_translation_has_no_wrap():
    source = np.arange(12 * 12 * 2).reshape(12, 12, 2)
    moved, valid = translate(source, 80)
    assert np.array_equal(moved[5:], source[:7])
    assert not valid[:5].any()
    assert valid[5:].all()
    with pytest.raises(ValueError):
        translate(source, 81)


def test_paste_preserves_target_outside_mask():
    source = np.ones((12, 12, 2))
    target = np.zeros_like(source)
    mask = np.zeros((12, 12), dtype=bool)
    mask[7, 3] = True
    result = paste(source, target, mask, 80)
    assert result.sum() == 2
    assert not target.any()
    mask[0, 0] = True
    with pytest.raises(ValueError):
        paste(source, target, mask, 80)


def test_masks_separate_center_and_surround():
    pixels = np.zeros((192, 192), dtype=bool)
    pixels[112:145, 32:64] = True
    result = masks(pixels, 80)
    assert result["strip5"].sum() == 60
    assert np.all(result["center"] <= result["halo1"])
    assert not (result["center"] & result["surround"]).any()
    assert np.array_equal(result["center"] | result["surround"], result["strip5"])


def test_contrast_metrics():
    from qwen_image21_phase_probe import contrast_metrics

    delta = np.ones((12, 12, 2))
    mask = np.ones((12, 12), dtype=bool)
    metrics = contrast_metrics(2 * delta, delta, mask)
    assert metrics == dict(cosine=1.0, gain=2.0, relative_error=1.0)
    assert contrast_metrics(0 * delta, delta, mask)["cosine"] is None
