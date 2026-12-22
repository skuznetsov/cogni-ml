"""Can the block-39 nuisance filter reject identity without deleting motion?"""

from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import hy_box_marked_reject as probe


def synthetic():
    c, m, d, other = np.eye(4, dtype=np.float32)
    # Big shared, spatially varying state. Only paint, print or caption moves.
    x = np.stack([other * 21, other * 17])
    return {
        "red-plus": x,
        "red-ring": x + m,
        "blue-plus": x + 5 * c,
        "blue-ring": x + 5 * c + m,
        "opposite": x + 5 * c + m - d,
    }


def test_equal_factor_weight_and_held_out_split():
    grams = probe.contrasts(synthetic(), np.eye(4, dtype=np.float32))
    assert np.array_equal(
        np.argmax(np.diagonal(grams, axis1=1, axis2=2), axis=1), [0, 1, 2]
    )
    folds = {9017: grams * np.nan, 35161: grams, 52489: grams * 9}
    q = probe.rejection_basis(folds, 9017, rank=2)
    clean = probe.remove(np.eye(4, dtype=np.float32), q)
    np.testing.assert_allclose(clean, np.diag([0, 0, 1, 1]), atol=1e-6)
    np.testing.assert_allclose(probe.remove(clean, q), clean, atol=1e-6)
    with pytest.raises(ValueError):
        probe.rejection_basis(folds, 9017, rank=3)
    with pytest.raises(ValueError):
        probe.rejection_basis(folds, 52489, rank=2)


def test_refuse_indistinguishable_motion():
    states = synthetic()
    states["opposite"] = states["blue-plus"]
    grams = probe.contrasts(states, np.eye(4, dtype=np.float32))
    folds = {s: grams for s in probe.model.SEEDS}
    with pytest.raises(ValueError, match="positive"):
        probe.rejection_basis(folds, 9017, rank=2)


def test_one_rounding_preserves_recipient_outside_basis():
    x = np.array([[[1, 2, 3, 4, 5]]], np.float32)
    y = x + 8
    u = np.eye(5, 4, dtype=np.float32)
    q = np.eye(4, 2, dtype=np.float32)
    z, info = probe.filtered_swap(x, y, u, q)
    assert z.dtype == torch.bfloat16
    assert z.tolist() == [[[1, 2, 10, 11, 5]]]
    assert info["retained_energy"] == pytest.approx(0.5)
    assert info["relative_coordinate_error"] == 0
    with pytest.raises(ValueError):
        probe.filtered_swap(x, x, u, q)
