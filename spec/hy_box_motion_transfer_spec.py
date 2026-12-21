"""Small deterministic controls for causal image edits and readout scoring."""

from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from hy_box_motion_trace import save_state
from hy_box_motion_transfer import Transfer, patch, projection, suffix
from hy_box_motion_score import (
    contrast_alignment,
    assess,
    paired_projection,
    path_features,
    suffix_start,
)


def test_transfer_changes_only_pair_contrast():
    mid = torch.arange(12).reshape(1, 12, 1).float()
    right, left = mid + 1, mid - 1
    donor = torch.full_like(mid, 10)
    assert torch.equal(patch("contrast", right, left, donor, 6), mid + 5)
    assert torch.equal(patch("contrast", right, left, right - left, 6), right)
    assert torch.equal(patch("flip", left, right, frames=6), right)
    edit = patch("late_contrast", right, left, donor, 6)
    assert torch.equal(edit[:, :8], right[:, :8])
    assert torch.equal(edit[:, 8:], mid[:, 8:] + 5)
    assert torch.equal(right, mid + 1)
    with pytest.raises(ValueError):
        patch("contrast", right, left, None, 6)


def test_half_time_preserves_midpoint_and_interpolates_per_site():
    mid = torch.arange(24).reshape(1, 12, 2).float()
    d = torch.arange(6).repeat_interleave(2).reshape(1, 12, 1).float()
    assert torch.equal(patch("half_time", mid + d, mid - d, frames=6), mid + d / 2)


def test_splice_only_runs_remaining_blocks_with_recipient_text():
    seen = []

    def advance(i, h, t):
        seen.append(i)
        return h + t, t + 1

    assert suffix(51, 10, 2, advance) == 15
    assert seen == [52, 53]
    assert suffix(53, 10, 2, advance) == 10


def test_reject_bad_state_and_keep_bfloat_bits(tmp_path):
    folder = tmp_path / "seed9017" / "left"
    folder.mkdir(parents=True)
    img = torch.tensor([0, 1.5, -0.125, 2048], dtype=torch.bfloat16)
    probe = Transfer(tmp_path, tmp_path)
    sig = save_state(folder, 1, 31, img)
    probe.records[9017, "left"] = ({"31": sig}, None)
    assert torch.equal(img, probe.state(9017, "left", 31, img))
    np.save(folder / "s1-b31.npy", np.zeros(4, dtype=np.int16))
    with pytest.raises(ValueError, match="Bad BF16"):
        probe.state(9017, "left", 31, img)


def test_projection_includes_off_axis_error():
    a, b = np.zeros(2), np.array([2.0, 0.0])
    r = projection(a, b, [1, 2])
    assert r["projection"] == 0.5 and r["off_axis"] == 1
    assert projection(a, b, b)["distance_to_donor"] == 0
    with pytest.raises(ValueError):
        projection(a, a, a)


def test_first_step_static_contrast_is_removed():
    a = np.zeros((2, 2, 3, 1))
    b = a + 17
    b[1, 1, :, 0] += [-1, 0, 1]
    b[0, 0, :, 0] += [1, 0, -1]
    scores = paired_projection(a, b)
    assert np.allclose(scores["projection"], [[-1, 0], [0, 1]])


def test_reject_no_motion_and_inverted_path():
    x = np.minimum(np.arange(30.0) * 5, 90)
    assert path_features(x)["hold"]
    assert not path_features(np.arange(30.0) * 5)["hold"]
    for bad in [np.zeros(30), -x]:
        m = assess(bad, x, np.ones(30))
        assert not m["heading"] and not m["velocity"] and not m["path"]
    assert not assess(x, x, np.zeros(30))["hold"]
    assert assess(x + 15, x, np.ones(30))["velocity"]
    with pytest.raises(ValueError):
        path_features(np.full(30, np.nan))


def test_unbroken_suffix_excludes_early_false_positive():
    assert suffix_start([True, False, True, True]) == 2
    assert suffix_start([True, False]) is None
    assert suffix_start([True, True]) == 0


def test_dynamic_contrast_removes_seed_specific_static_offset():
    a = np.arange(30).reshape(30, 1)
    result = contrast_alignment(a, 10 * a - 200)
    assert result["raw"] < 0.2
    assert result["dynamic"] == pytest.approx(1)
    assert result["reversed_time"] == pytest.approx(-1)
    assert contrast_alignment(a, np.ones_like(a))["dynamic"] is None


def test_confirmation_splices_only_one_block_and_one_step(tmp_path):
    probe = Transfer(tmp_path, tmp_path, flip_block=39)
    probe.seed = 9017
    left = torch.tensor([1.0])
    right = torch.tensor([2.0])
    probe.state = lambda seed, arm, i, like: left if arm == "left" else right

    def apply(index):
        return probe.after(index, left, None, None, None, None)

    probe.begin("flip", 1, left, 1)
    assert apply(31) is left
    assert apply(39) is right
    assert apply(53) is left
    probe.begin("flip", 2, left, 0.97)
    assert apply(39) is left
