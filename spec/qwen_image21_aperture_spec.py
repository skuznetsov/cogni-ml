"""Falsifiers for topology-aware latent composition."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
pytest.importorskip("mlx.core")
import qwen_image21_aperture as lab  # noqa: E402


def masks():
    a, b = np.zeros((2, 192, 192), bool)
    a[36:110, 35:80] = True
    b[44:124, 64:108] = True
    a[60:68, 50:58] = False
    b[60:68, 72:78] = False  # A is visible behind the hole in B.
    b[70:78, 90:98] = False
    return a, b


def test_surface_masks_obey_occlusion_and_exclude_filled_openings():
    a, b = masks()
    front, rear, rim, fixed, moved, edge = lab.regions(a, b, "ba")
    assert not np.any(front & rear)
    assert np.array_equal(front, b) and np.array_equal(rear, a & ~b)
    assert rear[61, 74] and not moved[61, 74]
    assert moved.sum() == fixed.sum() == 64
    assert not np.any(rim & (fixed | moved))
    assert edge[70, 90] and rim[69, 90]
    f, r, *_ = lab.regions(a, b, "ab")
    assert f[50, 70] and not r[50, 70] and front[50, 70]
    with pytest.raises(ValueError):
        lab.regions(a, b, "bad")


def test_packed_ideogram_quadrants_have_distinct_ownership():
    front, back = np.zeros((2, 192, 192), bool)
    front[0:8, 0:8] = 1
    back[0:16, 0:16] = 1
    assert np.array_equal(lab.ownership(front, back, "ideogram")[0, 0], [1, 0, 0, 0])
    assert lab.ownership(front, back, "qwen").shape == (12, 12, 1)


@pytest.mark.parametrize("model", ["qwen", "ideogram"])
def test_router_never_changes_remote_cells_even_when_trained(model):
    c = lab.comp.CHANNELS[model]
    z = np.random.default_rng(46).normal(size=(4, 12, 12, c)).astype("f")
    features = lab.features(*z, *masks(), "ab", model)
    net = lab.ApertureNet(model)
    data = [lab.mx.array(x[None]) for x in features]
    assert np.array_equal(np.asarray(net(*data))[0], features[1])
    net.out.bias = lab.mx.ones_like(net.out.bias)
    pred = np.asarray(net(*data))[0]
    active = features[-1][..., 0]
    assert active.any() and not active.all()
    assert pred[~active].tobytes() == features[1][~active].tobytes()
    assert np.any(pred[active] != features[1][active])


def test_bright_pixels_and_aperture_color_have_independent_gradients():
    mx = lab.mx
    mask = mx.ones((1, 2, 2, 1))
    x = mx.array(
        [
            [
                [[0.25, 0.25, 0.25], [-0.25, -0.25, -0.25]],
                [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
            ]
        ]
    )
    assert float(lab.hole_loss(x, mask)) > float(lab.hole_loss(x * 0, mask))
    g = np.asarray(mx.grad(lambda y: lab.hole_loss(y, mask))(x))
    assert g[0, 0, 0, 0] > 0 and g[0, 0, 1, 0] < 0
