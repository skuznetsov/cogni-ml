"""Regression and falsification tests for the shared composition basis."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import qwen_image21_composition_svd as lab  # noqa: E402


def test_projection_can_miss_all_heldout_energy():
    train = np.diag([8, 5, 4, 1]).astype(float)
    basis, energy = lab.fit_basis(train, 3)
    assert energy[2] == pytest.approx(105 / 106)
    np.testing.assert_allclose(lab.project(train[1], basis, 2), train[1])
    np.testing.assert_allclose(lab.project(train[3], basis, 3), 0)
    assert lab.capture(train[3], train[3]) == pytest.approx(0)
    assert lab.capture(train[3], 2 * train[3]) == pytest.approx(-3)
    with pytest.raises(ValueError):
        lab.fit_basis(train[:2], 3)


def test_masking_is_restricted_least_squares_not_zero_fill():
    basis = np.array([[1, 1, 0], [0, 0, 1]], float)
    basis[0] /= np.sqrt(2)
    mask = np.array([False, True, True])
    v = np.array([999.0, 4.0, 2.0])
    np.testing.assert_allclose(lab.project(v, basis, 1, mask), [0, 4, 0])
    np.testing.assert_allclose(lab.project(v, basis, 2, mask), [0, 4, 2])
    v[0] = -3
    np.testing.assert_allclose(lab.project(v, basis, 2, mask), [0, 4, 2])


def test_one_scalar_and_one_spatial_rank_are_different():
    # The held-out matrix is rank one, but orthogonal to the learned basis.
    d = np.diag([0.0, 1.0, 0.0, 0.0])
    basis = np.eye(16)[:1]
    assert lab.channel_energy(d, 1)[0] == pytest.approx(1)
    assert not lab.project(d.ravel(), basis, 1).any()


def test_kernel_predict_uses_only_source_features():
    rng = np.random.default_rng(9)
    a, b, bg = rng.normal(size=(3, 10, 12))
    x = lab.features(a, b, bg)
    assert x.shape == (10, 37)
    np.testing.assert_allclose(np.linalg.norm(x, axis=1), 2)
    y = rng.normal(size=(10, 6))
    w = lab.ridge(x, y)
    ref = np.linalg.solve(x.T @ x + 0.03 * np.eye(x.shape[1]), x.T @ y)
    np.testing.assert_allclose(x @ w, x @ ref, atol=1e-11)
    assert np.isfinite(lab.features(a, b, a)).all()


def test_source_prediction_without_joint_files_or_masks(tmp_path):
    # No test masks or test "ab" files exist. A predictor reading either must fail.
    fit = tmp_path / "fit" / "qwen"
    fit.mkdir(parents=True)
    d = tmp_path / "novel" / "qwen"
    (d / "z").mkdir(parents=True)
    (d.parent / "data").mkdir()
    rows = [
        dict(key=f"n{i:02d}_{g}", setting=i, regime=g, gap=v[0])
        for i in range(4)
        for g, v in lab.comp.GAPS.items()
    ]
    lab.comp.save_json(d.parent / "data/rows.json", rows)
    lab.comp.save_json(fit / "train.json", {"sources": []})
    channels = 144 * 64
    arrays = {}
    for name in ("full", "global"):
        arrays[name] = np.eye(32, channels, dtype=np.float32)
        arrays[name + "_w"] = np.zeros((channels * 3 + 1, 32), np.float32)
        arrays[name + "_w"][-1, 10] = 1
    np.savez(fit / "basis.npz", **arrays)
    for row in rows:
        for name in ("a", "b", "bg"):
            np.ones(channels, np.float32).tofile(d / "z" / f"{row['key']}_{name}.f32")
    lab.predict(d.parent, "qwen")
    lab.verify_source(d)
    assert np.fromfile(d / "latent/n00_far_predict8.f32", "<f4")[10] == 1
    assert np.fromfile(d / "latent/n00_far_predict16.f32", "<f4")[10] == 2
    (d / "latent/n00_far_predict32.f32").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="changed"):
        lab.verify_source(d)


def test_regression_counts_even_if_latent_error_falls():
    before = dict(object_mae=8.0, remote_mae=0.5, alpha_mae=0.02)
    corrected = dict(object_mae=2.0, remote_mae=1.0, alpha_mae=0.01, captured=0.99)
    assert not lab.meets_goal(corrected, before)
    corrected["remote_mae"] = 0.4
    assert lab.meets_goal(corrected, before)
    corrected["alpha_mae"] = 0.05
    assert not lab.meets_goal(corrected, before)


def test_transport_moves_only_residual_and_never_wraps():
    old = np.arange(48, dtype=np.float32).reshape(12, 2, 2)
    new = np.full_like(old, 7)
    prediction = old.copy()
    prediction[0, 1] += 2
    prediction[-1] += 100
    moved = lab.move_correction(old, prediction, new)
    expected = new.copy()
    expected[3, 1] = 9
    np.testing.assert_array_equal(moved, expected)
    np.testing.assert_array_equal(new, 7)
