"""Synthetic tests for post-hoc signed stripe measurements."""

import json
from pathlib import Path
import sys

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from qwen_image21_phase_detail_audit import (  # noqa: E402
    measure,
    quadrature,
    run,
    summarize,
)
from qwen_image21_phase_multi_audit import engraving_amplitude  # noqa: E402


def scene(amplitude=0.2, phase=0.0, ramp=0.0):
    image = np.full((192, 192, 3), 0.5)
    u = np.arange(-13, 13)
    image[83:109, 75:77] += (amplitude * np.cos(1.65 * u + phase) + ramp * u)[
        :, None, None
    ]
    return image


POSE = dict(x=96, y=96)


def test_flat_missing_and_undefined_reference():
    raw = quadrature(scene(), POSE)
    flat = quadrature(scene(amplitude=0, ramp=0.001), POSE)
    result = measure(flat, raw)
    assert result["amplitude_ratio"] < 1e-10
    assert result["phase_delta_rad"] is None
    assert result["complex_error_ratio"] == pytest.approx(1)
    assert measure(raw, flat)["complex_error_ratio"] is None
    assert measure(raw, flat)["amplitude_ratio"] is None


@pytest.mark.parametrize("phase", [np.pi, np.pi / 2, -0.7])
def test_phase_shift_cannot_pass_amplitude_only(phase):
    raw = quadrature(scene(), POSE)
    candidate = quadrature(scene(phase=phase, ramp=0.001), POSE)
    result = measure(candidate, raw)
    assert result["amplitude_ratio"] == pytest.approx(1)
    assert result["abs_phase_delta_rad"] == pytest.approx(abs(phase))
    assert result["complex_error_ratio"] == pytest.approx(2 * abs(np.sin(phase / 2)))
    if phase != np.pi:
        assert result["phase_delta_rad"] == pytest.approx(phase)


def test_amplitude_parity_with_previous_audit():
    raw = scene(phase=0.2)
    candidate = scene(amplitude=0.13, phase=-0.8, ramp=0.001)
    previous = engraving_amplitude(candidate, raw, POSE)
    current = measure(quadrature(candidate, POSE), quadrature(raw, POSE))
    assert current["amplitude_ratio"] == pytest.approx(previous["center"])
    assert current["phase_delta_rad"] == pytest.approx(-1)
    assert (
        measure(quadrature(raw, POSE), quadrature(raw, POSE))["complex_error_ratio"]
        == 0
    )


def test_summary_undefined_and_wrapped_phase():
    a = measure(np.exp(1j * 3.1), 1 + 0j)
    b = measure(np.exp(-1j * 3.1), 1 + 0j)
    c = measure(0j, 1 + 0j)
    summary = summarize([a, b, c])
    assert summary["phase_delta_rad"]["n"] == 2
    assert abs(summary["phase_delta_rad"]["mean"]) == pytest.approx(np.pi)
    assert summary["complex_error_ratio"]["n"] == 3


def test_run_selected_methods_and_fractional(tmp_path):
    for directory in ("oracle", "png/ideogram"):
        (tmp_path / directory).mkdir(parents=True)
    rows = [
        dict(
            key=f"p{i:02d}{axis}",
            split="test",
            b=POSE,
            dx=i if axis == "x" else 0,
            dy=i if axis == "y" else 0,
        )
        for i in range(1, 16)
        for axis in ("x", "y")
    ]
    (tmp_path / "rows.json").write_text(json.dumps(rows))
    for row in rows:
        key = row["key"]
        for path, image in [
            (tmp_path / "oracle" / f"{key}_b.png", scene()),
            (tmp_path / "png/ideogram" / f"{key}_b.png", scene()),
            (tmp_path / "png/ideogram" / f"{key}_regional.png", scene(phase=1)),
        ]:
            Image.fromarray(np.uint8(np.round(image * 255))).save(path)
    report = run(tmp_path, "ideogram", ["regional"])
    assert report["sweep"]["b"]["n"] == 30
    assert report["fractional"]["regional"]["n"] == 28
    assert report["cases"]["p01x"]["b"]["complex_error_ratio"] == 0
    assert report["fractional"]["regional"]["complex_error_ratio"]["mean"] > 0.9
    assert set(report["cases"]["p01x"]) == {"raw", "b", "regional"}
    with pytest.raises(ValueError, match="unique supported"):
        run(tmp_path, "ideogram", ["regional", "regional"])


def test_chroma_drift_can_leave_carrier_unchanged():
    from qwen_image21_phase_detail_audit import stripe_color

    original = scene()
    edited = original.copy()
    edited[83:109, 75:77] += [-0.1 * 0.0722 / 0.2126, 0, 0.1]
    edited[:30] = 0  # Ignore errors outside the strip.
    assert quadrature(original, POSE) == pytest.approx(quadrature(edited, POSE))
    result = stripe_color(edited, original, POSE)
    assert result["luma_mae"] == pytest.approx(0, abs=1e-12)
    assert result["blue_mae"] == pytest.approx(0.1)
    assert result["red_mae"] == pytest.approx(0.1 * 0.0722 / 0.2126)
    assert result["green_mae"] == 0


def test_opt_in_method_lists_preserve_defaults():
    from qwen_image21_phase_detail_audit import DEFAULT_METHODS, METHODS
    from qwen_image21_phase_multi_audit import ARMS, SUPPORTED
    from qwen_image21_phase_student_audit import METHODS as STUDENTS

    new = {
        "static_luma",
        "static_rgb",
        "carry_luma",
        "carry_rgb",
        "deep_rgb",
        "fold_rgb",
        "fold_features",
        "ch12",
        "ch32",
        "ch64",
        "chfull",
        "feature8",
        "feature32",
        "rgb48",
        "hybrid40",
        "hybrid48",
    }
    assert new <= set(METHODS) & set(SUPPORTED) & set(STUDENTS)
    assert not new.intersection(DEFAULT_METHODS)
    assert not new.intersection(ARMS)


@pytest.mark.parametrize(
    "method",
    [
        "carry_rgb",
        "fold_rgb",
        "fold_features",
        "ch12",
        "ch32",
        "ch64",
        "chfull",
        "feature8",
        "feature32",
        "rgb48",
        "hybrid40",
        "hybrid48",
    ],
)
def test_student_support_only_guards(tmp_path, method):
    from qwen_image21_phase_student_audit import (
        CHANNELS,
        CONTROL_KEYS,
        SWEEP_KEYS,
        run as audit,
    )

    codec = "qwen"
    out = tmp_path / "out" / codec
    png = tmp_path / "png" / codec
    z = tmp_path / "z" / codec
    for directory in (out, png, z):
        directory.mkdir(parents=True)
    rows = []
    logs = []
    for key in sorted(SWEEP_KEYS | CONTROL_KEYS):
        if key in SWEEP_KEYS:
            distance = int(key[1:3])
            dx, dy = (distance, 0) if key.endswith("x") else (0, distance)
        else:
            dx = dy = 0
        bypass = (dx or dy) % 16 == 0
        src = np.zeros((12, 12, CHANNELS[codec]), dtype="<f4")
        base = src.copy()
        if not bypass:
            base[0, 0, 0] = 1
        src.tofile(z / f"{key}_a.f32")
        for name in ("gated", "refined", method):
            base.tofile(out / f"{key}_{name}.f32")
            (png / f"{key}_{name}.png").write_bytes(b"same")
        rows.append(dict(key=key, dx=dx, dy=dy))
        logs.append(dict(key=key, **({"bypass": True} if bypass else {"tokens": 1})))
    (tmp_path / "rows.json").write_text(json.dumps(rows))
    (tmp_path / "refine-qwen.log").write_text("\n".join(map(json.dumps, logs)))
    with pytest.raises(ValueError, match="Localization requires"):
        audit(tmp_path, codec, method, localize=True)
    result = audit(tmp_path, codec, method)
    assert result["groups"]["pooled"]["outside_support_student_tokens"] == 0
    assert "normalized_squared_error" not in result["groups"]["pooled"]

    # Inject into a token outside the parent support.
    path = out / f"p01x_{method}.f32"
    changed = np.fromfile(path, dtype="<f4").reshape(12, 12, -1)
    changed[1, 1, 0] = 1
    changed.tofile(path)
    with pytest.raises(ValueError, match="outside parent support"):
        audit(tmp_path, codec, method)
    base = np.fromfile(out / "p01x_gated.f32", dtype="<f4")
    base.tofile(path)
    bypass = out / f"zero_{method}.f32"
    changed = np.fromfile(bypass, dtype="<f4")
    changed[0] = 1
    changed.tofile(bypass)
    with pytest.raises(ValueError, match="Stride bypass latent differs"):
        audit(tmp_path, codec, method)
    with pytest.raises(ValueError, match="Qwen only"):
        audit(tmp_path, "ideogram", "guided")
