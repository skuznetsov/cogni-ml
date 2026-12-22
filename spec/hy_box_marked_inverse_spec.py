"""Small CPU checks for the held-out inverse probe."""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import hy_box_marked_inverse as inv


def test_full_space_metrics_include_discarded_channels_and_caption_contrast():
    rng = np.random.default_rng(7)
    keys = (
        "blue-ring",
        "opposite",
        *inv.TARGETS,
        "red-ring-flip",
        "blue-plus-flip",
        "red-plus-flip",
    )
    states = {k: rng.normal(size=(5, 4)).astype(np.float32) for k in keys}
    u = np.eye(4, 2, dtype=np.float32)
    x, y, full, diff, contrast = inv.project(states, u, True)
    pred = rng.normal(size=y.shape).astype(np.float32)
    scores = inv.evaluate(y, full, diff, contrast, {"test": pred})["test"]
    ps = inv.pairs(states)
    for j, target in enumerate(inv.TARGETS):
        corrected = [ps[c][0] + pred[c, :, j] @ u.T for c in range(2)]
        for c, anchor in enumerate(inv.ANCHORS):
            truth = ps[c][1][j] - ps[c][0]
            actual = inv.energy(corrected[c] - ps[c][1][j]) / inv.energy(truth)
            assert scores[target]["captions"][anchor][
                "relative_squared_error"
            ] == pytest.approx(actual, rel=1e-6)
        true_diff = ps[1][1][j] - ps[0][1][j]
        err = inv.energy(corrected[1] - corrected[0] - true_diff) / inv.energy(
            true_diff
        )
        assert scores[target][
            "caption_contrast_relative_squared_distortion"
        ] == pytest.approx(err, rel=1e-6)


def test_location_uses_training_only_and_learners_do_not_refit_on_predict():
    torch.set_num_threads(1)
    rng = np.random.default_rng(3)
    xs = rng.normal(size=(2, 2, 6, 3)).astype(np.float32)
    ys = rng.normal(size=(2, 2, 6, 3, 3)).astype(np.float32)
    predict = inv.fit_models(xs, ys)
    held_out = rng.normal(size=(2, 6, 3)).astype(np.float32)
    first = predict(held_out)
    assert np.allclose(first["location"], ys.mean(axis=(0, 1)))
    assert np.all(first["zero"] == 0)
    assert set(first) == {"zero", "location", "ridge", "mlp"}
    predict(held_out * 100)
    for key, value in predict(held_out).items():
        assert np.array_equal(value, first[key])
        assert value.shape == (2, 6, 3, 3)


def test_projection_rejects_nonorthogonal_basis():
    with pytest.raises(ValueError, match="orthonormal"):
        inv.project({}, np.ones((4, 2), dtype=np.float32))
