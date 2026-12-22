"""The photo-penalty test must reject leakage and preserve the held-out split."""

from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import hy_box_marked_contrast as c


def test_penalty_separates_motion_and_appearance_on_disjoint_axes():
    r = np.zeros((1, 4, 3), dtype=np.float32)
    d = r + [1, 0, 0]
    a = r + [0, 6, 0]
    match = c.factor_grams(a, a + d, r, d)
    reverse = c.factor_grams(a + d, a, d, r)
    other = c.factor_grams(d, a + d, r, a)
    grams = {9017: other, 35161: match, 52489: reverse}
    u = c.basis(grams, 9017, rank=1)
    assert np.array_equal(u @ u.T, np.diag([1, 0, 0]))
    assert np.allclose(c.score_matrix(match), c.score_matrix(reverse))
    assert np.allclose(c.score_matrix(other), -c.score_matrix(match))
    with pytest.raises(ValueError, match="Insufficient"):
        c.basis(grams, 9017, rank=2)
    with pytest.raises(ValueError, match="contrasts"):
        c.score_matrix(c.factor_grams(r, d, r, d))
