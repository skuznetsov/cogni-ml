import numpy as np
import pytest
from PIL import Image

import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "restoration_score",
    Path(__file__).resolve().parents[1] / "scripts/qwen_image21_restoration_score.py",
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
CANDIDATES, CASES = module.CANDIDATES, module.CASES
edge_f1, evaluate, load_image, score = (
    module.edge_f1,
    module.evaluate,
    module.load_image,
    module.score,
)


def fixture_arrays():
    original = np.full((64, 64, 4), 255, dtype=np.uint8)
    original[:, :, :3] = 80
    original[20:44, 30:34, :3] = 220
    mask = np.zeros((64, 64), dtype=bool)
    mask[8:56, 8:56] = True
    return original, mask


def test_identity_and_channel_damage():
    original, mask = fixture_arrays()
    result = score(original, original.copy(), mask)
    assert result["roi_rgb_mae"] == 0
    assert result["roi_edge_f1"] == 1
    assert result["roi_channel_ssim"] == pytest.approx([1, 1, 1])
    candidate = original.copy()
    candidate[mask, 0] = 0
    damaged = score(original, candidate, mask)
    assert damaged["roi_rgb_mae"] > 0
    assert damaged["roi_channel_ssim"][0] < 1
    assert damaged["roi_channel_ssim"][1:] == pytest.approx([1, 1])


def test_outside_is_measured_independently():
    original, mask = fixture_arrays()
    candidate = original.copy()
    candidate[1, 1, 0] = 3
    candidate[1, 2, 1] = 200
    result = score(original, candidate, mask)
    assert result["roi_rgb_mae"] == 0
    assert result["outside_mismatch_pixels"] == 2
    assert result["outside_max_delta"] == 120


def test_edge_tolerance_and_flat_images():
    original, mask = fixture_arrays()
    rgb = original[:, :, :3]
    shifted = np.roll(rgb, 2, axis=1)
    distant = np.roll(rgb, 12, axis=1)
    assert edge_f1(rgb, shifted, mask) == pytest.approx(1)
    assert edge_f1(rgb, distant, mask) < 0.5
    flat = np.full_like(rgb, 80)
    assert edge_f1(flat, flat, mask) == 0
    candidate = flat.copy()
    candidate[mask] = 160
    assert edge_f1(flat, candidate, mask) == 0


def test_input_validation(tmp_path):
    path = tmp_path / "input.png"
    Image.new("RGB", (10, 10)).save(path)
    with pytest.raises(ValueError, match="512x512"):
        load_image(path)
    Image.new("RGBA", (512, 512), (0, 0, 0, 254)).save(path)
    with pytest.raises(ValueError, match="opaque"):
        load_image(path)
    Image.new("L", (512, 512), 128).save(path)
    with pytest.raises(ValueError, match="binary"):
        load_image(path, mask=True)


def test_evaluate_rejects_bad_masked_outside(tmp_path):
    original = np.full((512, 512, 3), 80, dtype=np.uint8)
    mask = np.zeros((512, 512), dtype=np.uint8)
    mask[100:200, 100:200] = 255
    for case in CASES:
        folder = tmp_path / case
        folder.mkdir()
        Image.fromarray(original).save(folder / "original.png")
        Image.fromarray(mask).save(folder / "mask.png")
        for name in CANDIDATES:
            Image.fromarray(original).save(folder / f"{name}.png")
    original[0, 0] = 0
    Image.fromarray(original).save(tmp_path / "sword" / "masked.png")
    with pytest.raises(ValueError, match="masked image differs outside"):
        evaluate(tmp_path)


def test_isolated_fill_and_wrongly_modified_lock():
    target, mask = fixture_arrays()
    data = target.copy()
    missing = mask.copy()
    missing[:, 32:] = False
    locked = mask & ~missing
    data[locked, :3] = 23
    partial = data.copy()
    partial[missing, :3] = 128
    direct = target.copy()
    direct[missing, :3] = 60
    res = module.compare_fill(target, mask, missing, data, partial, direct, data)
    assert res["hybrid_fill_mae"] == 0
    assert res["direct_fill_mae"] > 0
    assert res["locked_mismatch_pixels"] == 0
    assert res["locked_transfer_mae"] > 0
    changed = data.copy()
    changed[22, 33, 0] += 1
    assert (
        module.compare_fill(target, mask, missing, data, partial, direct, changed)[
            "locked_mismatch_pixels"
        ]
        == 1
    )
    with pytest.raises(ValueError, match="strict"):
        module.compare_fill(target, mask, mask, data, partial, direct, data)
    partial[27, 26, 0] = 8
    with pytest.raises(ValueError, match="partial"):
        module.compare_fill(target, mask, missing, data, partial, direct, data)


def test_native_conditioning_pixels_must_match(tmp_path):
    mask = np.zeros((512, 512), np.uint8)
    mask[15:20, 50:60] = 255
    source = np.full((512, 512, 4), 255, np.uint8)
    Image.fromarray(source).save(tmp_path / "edit-source.png")
    Image.fromarray(mask).save(tmp_path / "edit-mask.png")
    module.check_native_input(tmp_path, source, mask > 0)
    source[19, 55, 2] = 99
    with pytest.raises(ValueError, match="source"):
        module.check_native_input(tmp_path, source, mask > 0)
    source[19, 55, 2] = 255
    with pytest.raises(ValueError, match="mask"):
        module.check_native_input(tmp_path, source, mask == 0)


def test_native_alpha_is_preserved_and_counted(tmp_path):
    p = tmp_path / "x.png"
    a = np.full((512, 512, 4), 255, np.uint8)
    m = np.zeros(a.shape[:2], bool)
    m[10:100, 10:100] = True
    b = a.copy()
    b[40, 50, 3] = 254
    b[4, 7, 3] = 254
    Image.fromarray(b).save(p)
    with pytest.raises(ValueError, match="opaque"):
        load_image(p)
    result = score(a, load_image(p, generated=True), m)
    assert result["roi_nonopaque_pixels"] == 1
    assert result["outside_mismatch_pixels"] == 1
    assert result["outside_max_delta"] == 1
    b[40, 50, 3] = 0
    Image.fromarray(b).save(p)
    with pytest.raises(ValueError, match="opaque"):
        load_image(p, generated=True)
