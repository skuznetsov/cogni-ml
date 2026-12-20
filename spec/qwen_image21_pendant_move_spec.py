"""Falsifiers for single-object motion, depth and hidden-detail attribution."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import qwen_image21_pendant_move as lab  # noqa: E402


@pytest.mark.parametrize("dx", [-4, 0, 4])
def test_move_has_no_wrap_and_does_not_mutate_source(dx):
    x = np.arange(12 * 12).reshape(12, 12)
    expected = x.copy()
    moved = lab.translate(x, dx)
    for i in range(12):
        np.testing.assert_array_equal(
            moved[:, i], x[:, i - dx] if 0 <= i - dx < 12 else 0
        )
    np.testing.assert_array_equal(x, expected)


def test_visibility_is_ordered_and_local_global_support_is_disjoint():
    a = np.zeros((192, 192), bool)
    a[66:114, 32:80] = True
    b = lab.translate(a, 16)
    for order, winner in (("ab", 0), ("ba", 1)):
        visible, owners = lab.visibility(a, b, order)
        assert visible[winner, 5, 3] == 1
        assert visible[1 - winner, 5, 3] == 0
        assert visible[0, 5, 2] == visible[1, 5, 5] == 1
        np.testing.assert_allclose(owners.sum(0), 1)
        assert owners[2, 0, 0] == 1 and owners[2, 5, 3] == 0
        assert owners[2, 5, 1] == 0
        assert np.all(np.isin(owners[2], [0, 1]))
    with pytest.raises(ValueError):
        lab.visibility(a, b, "unknown")


def test_patch_at_edge_is_padded_not_wrapped():
    x = np.zeros((12, 12, 2))
    x[0, 0] = 7
    x[-1, -1] = 9
    patch = lab.patch(x, (0, 0))
    assert patch.sum() == 14
    placed = lab.place(patch, (0, 0))
    assert placed.sum() == 14
    assert (placed[0, 0] == 7).all()


def test_color_response_detects_erasure_and_leak_even_on_blue_front():
    front = np.array([[[20, 125, 200, 255]]], dtype=np.uint8)
    plain = np.array([[[120, 45, 55, 255]]], dtype=np.uint8)
    mask = np.ones((1, 1), bool)
    for pred, twin, gain in ((front, front, 0), (front, plain, 1), (plain, front, -1)):
        m = lab.response(pred, twin, front, plain, mask)
        assert m["gain"] == gain and m["ratio"] == abs(gain)
    with pytest.raises(ValueError):
        lab.response(front, plain, front, front, mask)


def test_global_residual_has_no_direct_write_to_the_object_or_its_halo():
    mask = np.zeros((192, 192), bool)
    mask[64:96, 64:96] = True
    _, owners = lab.visibility(mask, lab.translate(mask, 16), "ab")
    z = np.full((12, 12, 1), 10.0)
    parts, heads = [], {}
    for i, center in enumerate([(5, 5), (5, 6), None]):
        parts.append((center, owners[i], np.ones(1)))
        heads[f"ab_{i}_w"] = np.array([[i + 1.0]])
        heads[f"ab_{i}_basis"] = np.ones((1, lab.patch(z, center).size))
    local, final = lab.apply(z, parts, "ab", heads)
    np.testing.assert_array_equal(final[owners[2] == 0], local[owners[2] == 0])
    np.testing.assert_array_equal(local[owners[2] == 1], 10)
    np.testing.assert_allclose((final - local)[..., 0], owners[2] * 3)
    np.testing.assert_allclose(local[..., 0], 10 + owners[0] + 2 * owners[1])
    parts[0] = ((11, 11), owners[0], np.ones(1))
    with pytest.raises(ValueError, match="window"):
        lab.apply(z, parts, "ab", heads)


def test_alpha_counts_in_byte_equality_separately_from_rgb():
    x = np.zeros((2, 2, 4), np.uint8)
    y = x.copy()
    y[0, 1, 3] = 255
    stats = lab.region_error(x, y, np.ones((2, 2), bool))
    assert stats["mae"] == 0
    assert stats["exact"] == 0.75
    assert stats["alpha"] == 255 / 4


@pytest.mark.parametrize("order", ["ab", "ba"])
def test_priority_changes_only_real_occlusions_and_favors_front(order):
    a = np.zeros((192, 192), bool)
    a[64:96, 28:71] = True
    b = lab.translate(a, 27)
    weights, owners = lab.visibility(a, b, order, "smooth")
    biased, biased_owners = lab.visibility(a, b, order, "priority")
    overlap = lab.comp.packed(a & b)
    np.testing.assert_allclose(weights[:, ~overlap], biased[:, ~overlap], atol=1e-15)
    np.testing.assert_array_equal(owners, biased_owners)
    np.testing.assert_allclose(biased.sum(0), 1)
    front = 0 if order == "ab" else 1
    assert (biased[front, overlap] > weights[front, overlap]).all()
    assert (biased >= 0).all() and (biased <= 1).all()
    with pytest.raises(ValueError, match="policy"):
        lab.visibility(a, b, order, "missing")


def test_source_branch_never_opens_the_other_twin_or_target(tmp_path, monkeypatch):
    a, b0 = np.zeros((2, 192, 192), bool)
    a[60:110, 12:60] = True
    b0[60:110, 102:150] = True
    row = dict(key="n00", ax=12, ay=85, bx=38, by=85, dx=-64)
    monkeypatch.setattr(lab, "mask", lambda root, k, s: {"a": a, "b0": b0}[s])
    opened = []

    def read(path, model):
        opened.append(path.stem)
        return np.ones((12, 12, 64), np.float32)

    monkeypatch.setattr(lab.comp, "read_z", read)
    for plain in (True, False):
        for variant in lab.VARIANTS:
            opened.clear()
            lab.source(tmp_path, "qwen", row, "ab", plain, variant)
            assert opened == ["n00_bg", "n00_a", "n00_b0plain" if plain else "n00_b0"]
