"""Factor separation must survive crossed captions and leave-one-seed-out."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import hy_box_marked_svd as svd


def test_orthogonal_axes_and_known_interaction():
    paint, mark, cmd, combo = np.eye(4, dtype=np.float32)
    states = {
        key: np.tile(
            50 + a * paint + 2 * b * mark + 3 * c * cmd + b * c * combo, (6, 1)
        )
        for key, (a, b, c) in svd.DESIGN.items()
    }
    grams, info = svd.effects(states, grid=(2, 1, 3))
    assert info["energy"]["print:command"] == pytest.approx(6)
    assert info["energy"]["paint:command"] == 0
    assert info["interaction_fraction"]["print"] == pytest.approx(1 / 5)
    desc, axes = svd.describe(grams, rank=1)
    assert np.isclose(desc["angles_deg"]["paint:print"][0], 90)
    assert desc["spectra"]["command"]["r90"] == 1
    assert svd.captured(grams["print"], axes["paint"]) == 0
    assert svd.captured(grams["print"], axes["print"]) == pytest.approx(1)
    with pytest.raises(ValueError):
        svd.effects(
            {k: v for k, v in states.items() if k != "opposite"}, grid=(2, 1, 3)
        )


def test_spatial_ranking_excludes_test_seed_and_normalizes_each_map():
    def fold(weights):
        return {"spatial_energy": {k: [weights] for k in svd.FACTORS}}

    folds = {9017: fold([0, 10, 90]), 35161: fold([1, 8, 1]), 52489: fold([60, 40, 0])}
    for selected in svd.spatial_readout(folds, 9017, count=1).values():
        assert selected["indices"] == [1]
        assert selected["shares"]["print"] == pytest.approx(0.1)
    with pytest.raises(ValueError):
        svd.spatial_readout(folds, 9017, count=4)


def test_fitted_basis_ignores_held_out_and_balances_scales():
    shared = {
        k: np.diag([scale, 0.0, 0.0]) for k, scale in zip(svd.FACTORS, [10.0, 3.0, 1.0])
    }
    other = {
        k: np.diag([0.0, scale, 0.0]) for k, scale in zip(svd.FACTORS, [1.0, 5.0, 10.0])
    }
    folds = {9017: None, 35161: shared, 52489: other}
    fit = svd.training_grams(folds, 9017)
    for g in fit.values():
        np.testing.assert_allclose(g, np.diag([0.5, 0.5, 0]))
    with pytest.raises(ValueError):
        svd.leading(np.diag([1.0, 0.0, 0.0]), 2)


def test_validate_captures_and_reject_altered_bf16(tmp_path, monkeypatch):
    monkeypatch.setattr(svd, "SHAPE", (1, 2, 4))
    folder = tmp_path / "seed9017"
    tokens = folder / "tokens"
    tokens.mkdir(parents=True)
    hashes = {}
    for n, key in enumerate(svd.DESIGN):
        values = (np.arange(8, dtype=np.float32) - n).reshape(1, 2, 4)
        hashes[key] = svd.model.digest(values.tobytes())
        words = (values.view(np.uint32) >> 16).astype(np.uint16).view(np.int16)
        np.save(tokens / f"{key}.npy", words)
    svd.write(
        folder / "factors.json",
        dict(seed=9017, block=39, step=3, command="right", states=hashes),
    )
    states = svd.load_states(tmp_path, 9017)
    np.testing.assert_array_equal(states[key], values[0])
    words[0, 0, 0] ^= 1
    np.save(tokens / f"{key}.npy", words)
    with pytest.raises(ValueError, match="Invalid captured"):
        svd.load_states(tmp_path, 9017)


def test_prototypes_cannot_use_a_held_out_offset_or_donor_direction_label():
    means = {s: svd.labels(s).copy() for s in svd.model.SEEDS}
    assert svd.labels(9017)[0, 2] == -svd.labels(52489)[0, 2]
    means[9017][:, 1] += 1000
    for basis in (None, np.eye(3)):
        got = svd.readout(means, 9017, basis)
        assert got["paint"]["single_correct"] == 8
        assert got["command"]["single_correct"] == 8
        assert got["print"]["single_correct"] == 4
        assert got["print"]["ordered_correct"] == 4
