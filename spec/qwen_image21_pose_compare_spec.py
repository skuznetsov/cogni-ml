"""CPU-only checks for frozen pose runs and score summaries."""

from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import qwen_image21_pose_compare as compare  # noqa: E402
from qwen_image21_pose_student import crop  # noqa: E402


def fixture_run(tmp_path, monkeypatch):
    root = tmp_path / "root"
    root.mkdir()
    (root / "rows.json").write_text("[]")
    row = dict(
        key="p072_d0",
        source="p072",
        rotation=0,
        dx=1,
        dy=0,
        a=dict(x=80, y=80),
        b=dict(x=81, y=80),
    )
    source = compare.source_path(root, row)
    source.parent.mkdir(parents=True)
    np.zeros((12, 12, 64), dtype="<f4").tofile(source)
    model = tmp_path / "model"
    model.mkdir()
    for name in ("fit.json", "norm.npz", "student.safetensors"):
        (model / name).write_bytes(b"test")
    monkeypatch.setattr(compare, "checked_rows", lambda *_: [row])
    monkeypatch.setattr(compare, "load", lambda *_: ())

    def predict(z, r):
        out = z.copy()
        if r["dx"]:
            y, x = crop(r["b"])
            out[y : y + 8, x : x + 8] = 1
        return out

    monkeypatch.setattr(compare, "predict", predict)
    run = tmp_path / "run"
    compare.predict_run(root, run, {"start": model, "adamw": model}, 2)
    return root, run, row


def test_frozen_run(tmp_path, monkeypatch):
    root, run, row = fixture_run(tmp_path, monkeypatch)
    rows, arms, times = compare.verify(root, run)
    assert rows == [row] and arms == ["start", "adamw"]
    assert len(times[row["key"]]["start"]) == 2
    with pytest.raises(FileExistsError):
        compare.predict_run(root, run, {"start": tmp_path / "model"}, 1)
    (run / "z" / "p072_d0_start.f32").write_bytes(b"changed")
    with pytest.raises(ValueError, match="Prediction"):
        compare.verify(root, run)


def test_source_and_schedule_mutation(tmp_path, monkeypatch):
    root, run, row = fixture_run(tmp_path, monkeypatch)
    (root / "rows.json").write_text("[1]")
    with pytest.raises(ValueError, match="manifest"):
        compare.verify(root, run)
    (root / "rows.json").write_text("[]")
    compare.source_path(root, row).write_bytes(b"changed")
    with pytest.raises(ValueError, match="input"):
        compare.verify(root, run)


def test_names_and_nondeterminism():
    for names in (["a"], ["x", "x"], ["../x"], []):
        with pytest.raises(ValueError):
            compare.names_checked(names)
    count = iter([1, 2])
    with pytest.raises(ValueError, match="Nondeterministic"):
        compare.benchmark(lambda: np.array([next(count)], dtype="f"), 1)


def test_summary_signed_differences():
    base = dict(
        mark_hits=3,
        mark_extras=0,
        detail_pass=True,
        engraving_pass=True,
        joint_pass=True,
        opaque=True,
        combined=True,
        object_mae_native=0.1,
        object_mae_raw=0.2,
        marks_mae_native=0.1,
        engraving_mae_native=0.1,
        engraving_mae_raw=0.2,
        engraving_gain=-1.0,
        hole_iou=0.5,
        background_mae=0.1,
        halo_mae=0.1,
    )
    other = dict(base, engraving_gain=1.0)
    scores = dict(
        cases={"k": dict(start=base, adamw=other)},
        twins={"t": {"start": dict(response_gain_raw=-1.0)}},
    )
    out = compare.summary(
        scores, {"k": dict(start=[1.0, 2.0], adamw=[2.0, 3.0])}, ["start", "adamw"]
    )
    assert out["comparisons"]["adamw - start"]["engraving_gain"] == 2
    assert out["arms"]["start"]["twins"]["t"]["response_gain_raw"] == -1
    assert out["arms"]["start"]["calls_ms"]["p50"] == 1.5


def test_contrast_a_large_change_can_miss_the_pattern():
    target = np.array([1.0, 0.0])
    hit = compare.contrast_metrics(-target, target)
    assert hit == dict(projection=-1.0, norm_ratio=1.0, cosine=-1.0)
    miss = compare.contrast_metrics(np.array([0.0, 2.0]), target)
    assert miss == dict(projection=0.0, norm_ratio=2.0, cosine=0.0)
    assert compare.contrast_metrics(0 * target, target)["cosine"] is None
    with pytest.raises(ValueError):
        compare.contrast_metrics(target, 0 * target)


def test_twin_intervention_preserves_midpoint_and_inactive_tokens():
    pos = {"x": 96, "y": 96}
    stats = (np.zeros(64, "f"), np.arange(1, 65, dtype="f"), np.array([]))
    left = np.full((12, 12, 64), 4, "f")
    right = np.full_like(left, 2)
    target = np.zeros_like(left)
    target[..., 1] = 1
    pairs = compare.twin_intervention((left, right), (target, target * 0), pos, stats)
    for name, (a, b) in pairs.items():
        np.testing.assert_array_equal(a + b, left + right)
        np.testing.assert_array_equal(a[:2], left[:2])
        np.testing.assert_array_equal(b[10:], right[10:])
        assert a[5, 5, 0] - b[5, 5, 0] == (2 if name == "orthogonal" else 0)
        assert a[5, 5, 1] - b[5, 5, 1] == (2 if name == "parallel" else 0)
    assert set(pairs) == {"parallel", "orthogonal", "identical"}
    with pytest.raises(ValueError):
        compare.twin_intervention((left, right), (target, target), pos, stats)
