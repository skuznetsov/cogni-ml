"""CPU controls for marked scoring and provenance."""

import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import hy_box_marked_score as score
from hy_box_marked_measure_spec import scene


def test_motion_uses_common_frames_and_initial_median():
    def geometry(xs):
        return [None if x is None else {"table_xy": [x, 0]} for x in xs]

    a = geometry([0] * 8 + list(range(8, 32)))
    b = geometry([50] * 8 + [None] + [x + 50 for x in range(9, 32)])
    result = score.motion_compare(a, b)
    assert result["common_frames"] == 31
    assert result["rmse_px"] == pytest.approx(0)
    assert result["velocity_rmse_px_s"] == pytest.approx(0)
    assert result["end_delta_px"] == pytest.approx(0)
    missing = score.motion_compare([None] * 32, b)
    assert missing["rmse_px"] is None
    assert missing["velocity_pairs"] == 0


def test_opposite_paint_tracks_motion_without_recipient_appearance():
    red, blue = scene(), scene("blue", "ring")
    frames = [red, scene("blue", "ring", dx=20), scene(dx=30)]
    measured, geometry = score.measure_with_leakage(
        {"red": red, "blue": blue}, frames, "red"
    )
    assert all(g is not None for g in geometry)
    assert measured["frames"][1]["opposite_paint"]
    assert measured["frames"][1]["mark_status"] == "unmeasured"
    baseline, _ = score.measure_with_leakage(
        {"red": red, "blue": blue}, [red] * 3, "red"
    )
    paired = score.appearance_pairs(
        red, [red] * 3, frames, baseline, measured, geometry
    )
    assert paired["frames"][1]["paired"]
    assert paired["frames"][1]["paint_rgb_mae"] is None
    assert paired["frames"][1]["light_delta"]["front"] is None
    assert paired["frames"][1]["table_mae"] is not None


def test_hue_blind_track_handles_purple_and_scores_print_independently():
    sources = {"red": scene(), "blue": scene("blue", "ring")}
    purple = scene(dx=20)
    paint = purple[..., 0].astype(float) - purple[..., 2] > 80
    purple[paint] = [130, 50, 160]
    blue_plus = scene("blue", "plus", dx=40)
    clip = [sources["red"], purple, blue_plus, scene("blue", "ring", dx=60)]
    report, geo = score.silhouette(sources, clip, "red")
    assert all(g is not None for g in geo)
    x = np.array([g["table_xy"][0] for g in geo])
    assert x - x[0] == pytest.approx([0, 20, 40, 60], abs=1)
    assert [r["mark_status"] for r in report["frames"]] == [
        "match",
        "match",
        "match",
        "other",
    ]
    assert report["frames"][0]["red_minus_blue"] > 100
    assert report["frames"][1]["red_minus_blue"] == -30
    assert report["frames"][2]["red_minus_blue"] < -100


def test_case_hash_and_provenance(tmp_path, monkeypatch):
    monkeypatch.setattr(score, "FRAMES", 2)
    folder = tmp_path / "seed9017" / "recipient"
    (folder / "decoded").mkdir(parents=True)
    frames = np.zeros((2, 288, 512, 3), np.uint8)
    sample = np.zeros((30, 9, 16, 32), np.float32)
    np.save(folder / "sample.npy", sample)
    np.save(folder / "decoded" / "rgb.npy", frames)
    case = dict(
        seed=9017,
        op="recipient",
        reference="red",
        source="source",
        sha256=score.array_hash(sample),
        history="history",
        noise="noise",
        command="right",
    )
    hashes = dict(
        rgb_npy=score.file_hash(folder / "decoded" / "rgb.npy"),
        rgb_raw=score.array_hash(frames),
    )
    (folder / "case.json").write_text(json.dumps(case))
    receipt = folder / "decoded" / "hashes.json"
    receipt.write_text(json.dumps(dict(case=case, hashes=hashes)))
    got, _ = score.read_case(folder, "red", {"red": {"reference_sha256": "source"}})
    assert got == case
    hashes["rgb_raw"] = "wrong"
    receipt.write_text(json.dumps(dict(case=case, hashes=hashes)))
    with pytest.raises(ValueError, match="raw hash"):
        score.read_case(folder, "red", {"red": {"reference_sha256": "source"}})


def test_outer_table_keeps_frames_with_lost_geometry():
    original = np.full((3, 288, 512, 3), 100, dtype=np.uint8)
    altered = original.copy()
    altered[:, 65:255] = 0
    assert score.outer_table(original, altered)["rgb_mae"] == 0
    altered[-1, :, :] = 91
    metrics = score.outer_table(original, altered)
    assert metrics["frames"] == 3
    assert metrics["rgb_mae"] == pytest.approx(3)
    assert metrics["mean_luma_mae"] == pytest.approx(3)


def test_do_not_credit_a_caption_swap_or_decode_noise_change():
    cases = {
        op: dict(
            command=("left" if op == "donor" else "right"),
            noise="same",
            history=score.COLORS[op],
        )
        for op in score.OPS
    }
    common = dict.fromkeys(cases, ("noise", "cos", "sin"))
    score.check_pairing(35161, cases, common)
    with pytest.raises(ValueError, match="decoder inputs"):
        score.check_pairing(35161, cases, dict(common, projected=("new", "cos", "sin")))
    for key, value in [("command", "left"), ("noise", "new"), ("history", "blue")]:
        broken = dict(cases, projected=dict(cases["projected"], **{key: value}))
        with pytest.raises(ValueError):
            score.check_pairing(35161, broken, common)
