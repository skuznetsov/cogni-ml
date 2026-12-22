"""Synthetic checks for context indexing, pairing, and CPU inference."""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import hy_box_context_net as context


def test_neighbors_clamp_without_wrapping():
    idx = context.neighbors((2, 2, 3))
    assert idx.shape == (12, 27)
    assert idx[0, 13] == 0
    assert idx[0, 0] == 0
    assert idx[0, 26] == 10
    assert idx[-1, 26] == 11
    np.testing.assert_array_equal(idx[:, 13], np.arange(12))


def test_pairing_uses_same_caption_target_and_opposite_anchor():
    keys = {key for pair in context.PAIRS for key in pair}
    states = {key: np.full((3, 4), n, np.float32) for n, key in enumerate(sorted(keys))}
    basis = np.eye(4, dtype=np.float32)
    for (d, x, y), (dk, xk, tk) in zip(context.pairs(states, basis), context.PAIRS):
        np.testing.assert_array_equal(d, states[dk])
        np.testing.assert_array_equal(x, states[xk])
        np.testing.assert_array_equal(y, states[dk] - states[tk])


@pytest.mark.parametrize("pointwise", [False, True])
def test_fit_roundtrip_and_input_validation(pointwise):
    torch.set_num_threads(1)
    grid, rank = (2, 2, 3), 4
    rng = np.random.default_rng(1)
    d, x = [rng.standard_normal((12, rank), dtype=np.float32) for _ in range(2)]
    arrays = context.fit(
        [(d, x, d - x)], pointwise=pointwise, epochs=3, grid=grid, rank=rank
    )
    predict = context.predictor(arrays, grid=grid, rank=rank)
    out = predict(d, x)
    assert out.shape == d.shape and out.dtype == np.float32
    assert np.isfinite(out).all()
    with pytest.raises(ValueError):
        predict(d.astype(np.float64), x)
    with pytest.raises(ValueError):
        predict(d[:-1], x)
    assert context.metrics(np.zeros_like(d), d)["r2_vs_zero"] == 0


def test_pointwise_ignores_neighbors():
    torch.set_num_threads(1)
    grid, rank = (2, 2, 3), 4
    net = context.ContextNet(rank=rank, pointwise=True)
    torch.nn.init.normal_(net.output.weight)
    torch.nn.init.normal_(net.skip.weight)
    idx = torch.from_numpy(context.neighbors(grid))
    a = torch.randn(12, 2 * rank)
    b = a.clone()
    b[1:] += 100
    torch.testing.assert_close(net(a, idx)[0], net(b, idx)[0])


def test_context_can_use_neighbor():
    torch.set_num_threads(1)
    grid, rank = (2, 2, 3), 4
    net = context.ContextNet(rank=rank)
    torch.nn.init.normal_(net.output.weight)
    idx = torch.from_numpy(context.neighbors(grid))
    a = torch.randn(12, 2 * rank)
    b = a.clone()
    b[1:] += 100
    assert not torch.allclose(net(a, idx)[0], net(b, idx)[0])


def test_load_predictor_selects_kind_and_checks_basis(tmp_path, monkeypatch):
    import hashlib
    import json

    basis = np.zeros((2048, 128), dtype=np.float32)
    models = {}
    for kind in ("context", "pointwise"):
        path = tmp_path / f"9017-{kind}.npz"
        np.savez(path, marker=np.asarray(kind))
        models[kind] = {"sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    meta = dict(
        seed=9017,
        training=list(context.transfer.split(9017)),
        basis_sha256=context.digest(basis),
        models=models,
    )
    (tmp_path / "9017.json").write_text(json.dumps(meta))
    monkeypatch.setattr(context, "predictor", lambda arrays: str(arrays["marker"]))
    assert context.load_predictor(tmp_path, 9017, basis) == "context"
    assert (
        context.load_predictor(tmp_path, 9017, basis, kind="pointwise") == "pointwise"
    )
    with pytest.raises(ValueError):
        context.load_predictor(tmp_path, 9017, basis, kind="unknown")
    basis[0, 0] = 1
    with pytest.raises(ValueError):
        context.load_predictor(tmp_path, 9017, basis)
