"""Synthetic checks for the native PNG audit."""

from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from qwen_image21_phase_multi_audit import measure, regions, summarize  # noqa: E402


def test_partition_and_vacated_include_contour():
    mask = np.zeros((16, 16, 3))
    mask[4:12, 6:12, 2] = 1
    parts = regions(mask, 4, 0)
    np.testing.assert_array_equal(
        sum(parts[k].astype(int) for k in ("interior", "contour", "background")),
        np.ones((16, 16)),
    )
    assert parts["interior"].sum() == 8
    assert parts["vacated"].sum() == 32
    assert (parts["vacated"] & parts["contour"]).any()
    assert not (parts["vacated"] & parts["interior"]).any()


def test_defect_localization_and_equal_case_weight():
    mask = np.zeros((16, 16, 3))
    mask[4:12, 6:12, 2] = 1
    parts = regions(mask, 4, 0)
    target = np.zeros_like(mask)
    candidate = target.copy()
    candidate[parts["vacated"]] = 1
    defect = measure(candidate, target, parts)
    perfect = measure(target, target, parts)
    assert defect["vacated"]["rgb_mae_bytes"] == 255
    assert defect["interior"]["rgb_mae_bytes"] == 0
    assert defect["contour"]["rgb_mae_bytes"] > 0
    assert summarize([defect, perfect])["regions"]["vacated"]["rgb_mae_bytes"] == 127.5


def test_empty_regions_and_dimension_guard():
    image = np.zeros((5, 5, 3))
    parts = regions(image, 0, 0)
    result = measure(image, image, parts)
    assert result["interior"]["rgb_mae_bytes"] is None
    assert summarize([result])["regions"]["vacated"]["n"] == 0
    with pytest.raises(ValueError, match="dimensions"):
        measure(image[:2], image, parts)


def test_native_png_run_and_fractional_exclusion(tmp_path):
    import json

    from PIL import Image

    from qwen_image21_phase_multi_audit import ARMS, run

    for directory in ("oracle", "masks", "png/ideogram"):
        (tmp_path / directory).mkdir(parents=True)
    rows = [
        dict(
            key=f"p{i:02d}{axis}",
            split="test",
            b=dict(x=80, y=66),
            dx=i if axis == "x" else 0,
            dy=i if axis == "y" else 0,
        )
        for i in range(1, 16)
        for axis in ("x", "y")
    ]
    (tmp_path / "rows.json").write_text(json.dumps(rows))
    target = np.zeros((192, 192, 3), dtype=np.uint8)
    mask = target.copy()
    mask[50:70, 50:70, 2] = 255
    defect = target.copy()
    defect[54:66, 54:66] = 255
    for row in rows:
        key = row["key"]
        Image.fromarray(target).save(tmp_path / "oracle" / f"{key}_b.png")
        Image.fromarray(mask).save(tmp_path / "masks" / f"{key}_b.png")
        for arm in ARMS:
            image = defect if key == "p08x" and arm == "multi" else target
            Image.fromarray(image).save(tmp_path / "png/ideogram" / f"{key}_{arm}.png")
    result = run(tmp_path, "ideogram")
    assert result["sweep"]["multi"]["n"] == 30
    assert result["fractional"]["multi"]["n"] == 28
    assert result["sweep"]["multi"]["regions"]["interior"]["rgb_mae_bytes"] > 0
    assert result["fractional"]["multi"]["regions"]["interior"]["rgb_mae_bytes"] == 0


def test_phase_insensitive_probe_finds_shift_but_rejects_smooth_ramp():
    from qwen_image21_phase_multi_audit import engraving_amplitude

    scene = np.full((192, 192, 3), 0.5)
    scene[:, 75:77] += 0.25 * np.cos(np.arange(192) * 1.65)[:, None, None]
    pose = {"x": 96, "y": 96}
    # A pure phase shift keeps the sinusoidal amplitude even with a luminance ramp.
    ramp = 0.001 * np.arange(192)[:, None, None] + np.zeros_like(scene)
    phase = engraving_amplitude(np.roll(scene, 1, axis=0) + ramp, scene, pose)
    assert phase["center"] == pytest.approx(1.0)
    horizontal = engraving_amplitude(np.roll(scene, 2, axis=1), scene, pose)
    assert horizontal["center"] == pytest.approx(0.0, abs=1e-10)
    assert horizontal["nearby_max"] == pytest.approx(1.0)
    assert engraving_amplitude(ramp, scene, pose)["nearby_max"] < 1e-10
    assert engraving_amplitude(scene, ramp, pose) is None
