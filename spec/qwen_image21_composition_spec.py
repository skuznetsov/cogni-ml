"""Falsifiers for the two-object composition lab."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import qwen_image21_composition as lab  # noqa: E402


def masks(gap):
    a = np.zeros((192, 192), bool)
    b = a.copy()
    a[64:112, 32:64] = True
    b[64:112, 64 + gap : 96 + gap] = True
    return a, b


def test_geometry_and_contact_without_wrap():
    a, b = masks(56)
    assert not lab.zones(a, b, 56)["seam"].any()
    with pytest.raises(ValueError):
        lab.zones(a, b, 0)
    a, b = masks(0)
    z = lab.zones(a, b, 0)
    assert z["seam"].sum() == 6
    assert z["seam1"].sum() == 20
    a, b = masks(-16)
    assert lab.zones(a, b, -16)["seam"].sum() == 3
    a, b = masks(0)
    b[:] = False
    b[130:151, 64:96] = True
    with pytest.raises(ValueError):
        lab.zones(a, b, 0)


def test_addition_is_order_blind_and_cut_is_privileged():
    a, b = masks(-16)
    bg = np.full(a.shape, 10, np.float32)
    za, zb = bg + a * 3, bg + b * 5
    total = lab.add(za, zb, bg)
    assert np.array_equal(total, lab.add(zb, za, bg))
    assert (total[a & b] == 18).all()
    front = lab.add(za, bg + (b & ~a) * 5, bg)
    assert (front[a & b] == 13).all()
    np.testing.assert_array_equal(lab.add(za, bg, bg), za)
    with pytest.raises(ValueError):
        lab.add(za, zb, bg * np.nan)


def test_zero_residual_and_known_remote_defect():
    z = lab.zones(*masks(0), 0)
    full = np.ones((12, 12, 64), np.float32)
    s, weights = lab.latent(full, full, full * 0, z)
    assert s["relative"] == 0 and s["outside1"] is None
    assert sum(weights) == 0
    corrupted = full.copy()
    corrupted[5, 4, 0] += 3
    corrupted[11, 11, 1] += 4
    s, weights = lab.latent(corrupted, full, full * 0, z)
    assert s["outside1"] == pytest.approx(16 / 25)
    assert s["seam1"] == pytest.approx(9 / 25)
    assert s["top90"] == 2 and sum(weights) == pytest.approx(1)
    assert s["relative"] == pytest.approx(5 / 96)
    with pytest.raises(ValueError):
        lab.latent(corrupted, full, full, z)


def test_decoded_rgb_and_alpha_have_independent_failures():
    a, b = masks(0)
    z = lab.zones(a, b, 0)
    truth = np.full((192, 192, 4), 255, np.uint8)
    bad = truth.copy()
    bad[0, 0, 2] = 0
    bad[65, 63, 3] = 3
    m = lab.decoded(bad, truth, truth, a | b, z)
    assert m["remote_max"] == 255 and m["object_mae"] == 0
    assert m["alpha_min"] == 3 and m["alpha_mae"] > 0
    assert m["mae"] == pytest.approx(255 / (192 * 192 * 3))


def test_alpha_can_corrupt_a_composite_with_perfect_rgb():
    a, b = masks(0)
    z = lab.zones(a, b, 0)
    truth = np.full((192, 192, 4), 255, np.uint8)
    bad = truth.copy()
    bad[..., 3] = 0
    m = lab.decoded(bad, truth, truth, a | b, z)
    assert m["alpha_low"] == 1.0 and m["target_alpha_low"] == 0.0
    assert m["mae"] == m["on_white"] == 0
    assert m["on_black"] == 255
    assert m["seam1_energy"] is None


def test_oracle_cannot_change_non_seam_cells():
    z = lab.zones(*masks(0), 0)
    target = np.zeros((12, 12, 64), np.float32)
    guess = np.ones_like(target)
    corrected = np.where(z["seam1"][..., None], target, guess)
    lab.check_repair(corrected, target, guess, z["seam1"])
    corrected[11, 11, 1] = 0
    with pytest.raises(ValueError):
        lab.check_repair(corrected, target, guess, z["seam1"])


def test_remote_only_error_is_outside_both_rings():
    a, b = masks(56)
    z = lab.zones(a, b, 56)
    bg = np.zeros((12, 12, 64), np.float32)
    target = np.ones_like(bg)
    guess = 2 * target
    repaired = lab.keep_remote(guess, target, z)
    metrics, _ = lab.latent(repaired, target, bg, z)
    assert metrics["outside1"] == pytest.approx(1)
    assert (repaired[z["union1"]] == target[z["union1"]]).all()
    assert (repaired[~z["union1"]] == guess[~z["union1"]]).all()


def test_locked_prediction_rejects_source_or_sum_change(tmp_path):
    for sub in ("data", "qwen/z", "qwen/pred"):
        folder = tmp_path / sub
        folder.mkdir(parents=True)
        (folder / "value").write_bytes(b"source")
    lab.save_json(tmp_path / "qwen/locked.json", lab.hashes(tmp_path, "qwen"))
    lab.verify(tmp_path, "qwen")
    for sub in ("data", "qwen/z", "qwen/pred"):
        path = tmp_path / sub / "value"
        path.write_bytes(b"edited")
        with pytest.raises(ValueError, match="changed"):
            lab.verify(tmp_path, "qwen")
        path.write_bytes(b"source")
