"""Falsifiers for mixed-cell motion, decoder losses and source-only inference."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import qwen_image21_pendant_move as move  # noqa: E402


@pytest.mark.parametrize("dx,dy", [(-3, 1), (-5, -1), (12, 1), (0, -12)])
def test_both_axes_are_cropped_without_wrap(dx, dy):
    x = np.arange(12 * 12 * 3).reshape(12, 12, 3)
    got = move.shift(x, dx, dy)
    for y, col in np.ndindex(12, 12):
        valid = 0 <= y - dy < 12 and 0 <= col - dx < 12
        np.testing.assert_array_equal(got[y, col], x[y - dy, col - dx] if valid else 0)


def test_vertical_motion_rejects_off_grid_or_clipped_source(monkeypatch):
    a, b0 = np.zeros((2, 192, 192), bool)
    a[0:60, 12:60] = True
    b0[8:66, 80:128] = True
    monkeypatch.setattr(move, "mask", lambda root, k, s: {"a": a, "b0": b0}[s])
    for dy in (-16, 3):
        with pytest.raises(ValueError, match="Clipped"):
            move.geometry(None, dict(key="m00", ax=12, bx=32, dx=-48, dy=dy))


@pytest.fixture
def lab():
    pytest.importorskip("mlx.core")
    import qwen_image21_mixed_cells

    return qwen_image21_mixed_cells


def test_fold_excludes_both_heights_of_each_training_design(lab):
    assignments = [lab.fold({"key": f"f{i:02d}"}) for i in range(64)]
    assert assignments[:32] == assignments[32:]
    assert [assignments.count(i) for i in range(4)] == [16] * 4


def test_selection_only_mixed_cells_including_fully_hidden_layer(lab):
    a, b = np.zeros((2, 192, 192), bool)
    a[:16, :48] = True
    b[:16, 16:32] = True
    b[:16, 40:48] = True
    b[25, 50] = True
    expected = np.zeros((12, 12), bool)
    expected[0, 1:3] = True
    expected[1, 3] = True
    np.testing.assert_array_equal(lab.selection(a, b), expected)
    ab = lab.subcells(a, b, "ab").reshape(12, 12, 16, 3)
    ba = lab.subcells(a, b, "ba").reshape(12, 12, 16, 3)
    assert ab[0, 2, :, 1].sum() == 0 and ba[0, 2, :, 1].sum() == 8
    np.testing.assert_array_equal(ab[..., 2], ba[..., 2])


@pytest.mark.parametrize("channels", [64, 128])
def test_mixer_identity_init_and_inactive_bytes_after_nonzero_update(lab, channels):
    mx = lab.mx
    net = lab.Mixer(channels)
    x = mx.ones((1, 12, 12, channels * 3 + 49))
    z = np.random.default_rng(11).normal(size=(1, 12, 12, channels)).astype("f")
    z[0, 10, 2, 0] = -0.0
    choices = mx.ones(z.shape[:-1] + (3, channels))
    mask = np.zeros(z.shape[:-1], bool)
    mask[0, 2:4, 2:5] = True

    def run():
        return np.asarray(net(x, mx.array(z), choices, mx.array(mask[..., None])))

    np.testing.assert_array_equal(run(), z)
    net.out.bias = mx.ones_like(net.out.bias)
    result = run()
    assert result[~mask].tobytes() == z[~mask].tobytes()
    assert np.all(result[mask] != z[mask])


@pytest.mark.parametrize("channels", [3, 4])
def test_decoder_terms_distinguish_visibility_contour_opacity(lab, channels):
    mx = lab.mx
    t = np.ones((2, 8, 8, channels), "f")
    m = np.zeros((1, 8, 8, 1), "f")
    m[:, 2:6, 2:6] = 1
    band = np.ones_like(m)
    args = list(map(mx.array, (t, np.zeros_like(t[:1, :, :, :3]), m, m, m, band)))

    def values(x):
        return np.asarray(mx.stack(lab.losses(mx.array(x), *args)))

    np.testing.assert_array_equal(values(t), 0)
    shifted = t.copy()
    shifted[0, 3:5, 3:5, :3] -= 0.5
    v, c, o, g = values(shifted)
    assert v > 0 and c > 0 and o > 0 and g == 0
    both = t.copy()
    both[:, 3:5, 3:5, :3] -= 0.25
    assert (
        values(both)[0] < v
    )  # Paired contrast must change even at equal per-image bias.
    light = t.copy()
    light[..., :3] += 0.5
    assert values(light)[2] == 0
    if channels == 4:
        transparent = t.copy()
        transparent[0, 3, 3, 3] = 0.1
        alpha = values(transparent)
        assert alpha[2] > 0
        np.testing.assert_array_equal(alpha[[0, 1, 3]], 0)
    for i in range(3):
        grad = mx.grad(lambda pixels: lab.losses(pixels, *args)[i])(mx.array(shifted))
        assert np.isfinite(np.asarray(grad)).all() and np.any(np.asarray(grad))


def test_test_panel_rejects_duplicate_motion_even_with_all_keys(tmp_path, lab):
    import json
    import itertools

    rows = [
        dict(key=f"m{i:02d}", dx=x, dy=y, background=s)
        for i, (x, y, s) in enumerate(
            itertools.product((-48, -80), (-16, 16), ("flat", "texture"))
        )
    ]
    (tmp_path / "data").mkdir()
    p = tmp_path / "data/rows.json"
    p.write_text(json.dumps(rows))
    assert lab.test_rows(tmp_path) == rows
    rows[1]["background"] = rows[0]["background"]
    p.write_text(json.dumps(rows))
    with pytest.raises(ValueError, match="diagonal"):
        lab.test_rows(tmp_path)


def test_directional_backing_is_not_absolute_color_distance(lab):
    bg = np.zeros((3, 3, 4), np.uint8)
    target = np.full_like(bg, 100)
    m = np.ones((3, 3), bool)
    assert lab.backing(target - 50, target, bg, m) > 0.45
    assert lab.backing(target + 50, target, bg, m) == 0


def test_opening_only_counts_exposed_plane_not_other_layer(lab):
    a, b = np.zeros((2, 16, 16), bool)
    b[2:10, 2:10] = True
    b[4:8, 4:8] = False
    a[4:6, 4:8] = True
    expected = np.zeros_like(a)
    expected[6:8, 4:8] = True
    np.testing.assert_array_equal(lab.opening(b, a), expected)
    b[2:4, 6] = False
    assert not lab.opening(b, a).any()
