"""Offline tests for the phase student correction audit."""

import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from qwen_image21_phase_student_audit import CHANNELS, run, split_cells  # noqa: E402


def fixture(root, codec="qwen"):
    channels = CHANNELS[codec]
    rows = [
        dict(
            key=f"p{i:02d}{axis}",
            dx=i if axis == "x" else 0,
            dy=i if axis == "y" else 0,
        )
        for i in range(1, 16)
        for axis in ("x", "y")
    ]
    rows.extend(
        dict(key=key, dx=dx, dy=dy)
        for key, dx, dy in (
            ("zero", 0, 0),
            ("whole_x", 16, 0),
            ("whole_y", 0, 16),
            ("old_00", 0, 80),
            ("old_12", 0, 80),
            ("swap_x", 8, 0),
            ("swap_y", 0, 8),
            ("minus_x", -7, 0),
            ("minus_y", 0, -11),
        )
    )
    for directory in ("z", "out", "png"):
        (root / directory / codec).mkdir(parents=True)
    (root / "rows.json").write_text(json.dumps(rows))
    logs = []
    for row in rows:
        key = row["key"]
        src = np.zeros((12, 12, channels), dtype="<f4")
        gated = src.copy()
        if key != "zero":
            gated[0, 0] = 1
        refined = gated.copy()
        bypass = (row["dx"] or row["dy"]) % (16 if codec == "qwen" else 8) == 0
        if not bypass:
            refined[0, 0] += 2
        src.tofile(root / "z" / codec / f"{key}_a.f32")
        for name, value in (
            ("gated", gated),
            ("refined", refined),
            ("student", refined),
        ):
            value.tofile(root / "out" / codec / f"{key}_{name}.f32")
            (root / "png" / codec / f"{key}_{name}.png").write_bytes(b"native")
        logs.append(
            dict(key=key, tokens=1) if not bypass else dict(key=key, bypass=True)
        )
    (root / f"refine-{codec}.log").write_text("\n".join(map(json.dumps, logs)))
    return root


def test_perfect_and_pooled_correction(tmp_path):
    root = fixture(tmp_path)
    result = run(root, "qwen")
    for group, count in (("x", 15), ("y", 15), ("pooled", 30)):
        score = result["groups"][group]
        assert score["n"] == count
        assert score["normalized_squared_error"] == 0
        assert score["cosine"] == pytest.approx(1)
        assert score["outside_support_student_tokens"] == 0
    assert result["cases"]["zero"]["bypass"]


def test_defective_student_is_measured(tmp_path):
    root = fixture(tmp_path)
    path = root / "out/qwen/p01x_student.f32"
    values = np.fromfile(path, "<f4").reshape(12, 12, 64)
    values[0, 0] = 1
    values[1, 0] = 3
    values.tofile(path)
    score = run(root, "qwen")["groups"]["x"]
    assert score["normalized_squared_error"] == pytest.approx(13 / 60)
    assert score["cosine"] < 1
    assert score["outside_support_student_tokens"] == 1


@pytest.mark.parametrize(
    "kind", ["latent", "png", "zero", "nonfinite", "duplicate", "log"]
)
def test_reject_invalid_inputs(tmp_path, kind):
    root = fixture(tmp_path)
    if kind in ("latent", "zero", "nonfinite"):
        key = "zero" if kind == "zero" else "whole_x" if kind == "latent" else "p01x"
        path = root / f"out/qwen/{key}_student.f32"
        values = np.fromfile(path, "<f4")
        values[0] = np.nan if kind == "nonfinite" else 42
        values.tofile(path)
    elif kind == "png":
        (root / "png/qwen/zero_student.png").write_bytes(b"different")
    elif kind == "duplicate":
        path = root / "rows.json"
        rows = json.loads(path.read_text())
        path.write_text(json.dumps(rows + rows[:1]))
    else:
        path = root / "refine-qwen.log"
        path.write_text(path.read_text().replace('"tokens": 1', '"tokens": 2', 1))
    with pytest.raises(ValueError):
        run(root, "qwen")


def test_stride_eight_excludes_aligned_sweep(tmp_path):
    root = fixture(tmp_path, "ideogram")
    result = run(root, "ideogram")
    assert result["cases"]["swap_x"]["bypass"]
    assert result["groups"]["pooled"]["n"] == 28


def test_reject_missing_sweep_key_even_when_log_matches(tmp_path):
    root = fixture(tmp_path)
    rows_path = root / "rows.json"
    rows = json.loads(rows_path.read_text())
    rows_path.write_text(json.dumps(rows[1:]))
    log = root / "refine-qwen.log"
    log.write_text("\n".join(log.read_text().splitlines()[1:]))
    with pytest.raises(ValueError, match="30 sweep"):
        run(root, "qwen")


def test_sign_bit_change_is_visible_even_with_zero_numerical_error(tmp_path):
    root = fixture(tmp_path)
    path = root / "out/qwen/p01x_student.f32"
    z = np.fromfile(path, "<f4")
    z[-1] = -0.0
    z.tofile(path)
    result = run(root, "qwen")["groups"]["pooled"]
    assert result["normalized_squared_error"] == 0
    assert result["outside_support_student_tokens"] == 1


def test_region_breakdown_does_not_count_empty_support_or_straddling_cells_twice():
    selected = np.zeros((12, 12), dtype=bool)
    selected[0, :3] = True
    stationary = np.ones((192, 192), dtype=bool)
    stationary[15, 15:17] = False
    stationary[32, 32] = False
    parts = split_cells(selected, stationary)
    assert parts["object"].sum() == 2
    assert parts["ring"].sum() == 1
    assert not (parts["object"] & parts["ring"]).any()
    np.testing.assert_array_equal(parts["object"] | parts["ring"], selected)
