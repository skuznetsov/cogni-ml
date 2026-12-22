"""Norm, prefix and held-out-target guards for shifted transfers."""

import numpy as np
import pytest
import torch

import hy_box_context as exp


def inputs():
    rng = np.random.default_rng(83)
    u = np.linalg.qr(rng.normal(size=(48, 16)))[0].astype(np.float32)
    d, x = (
        torch.from_numpy(rng.normal(size=(2048, 48))).bfloat16().float().numpy()
        for _ in range(2)
    )
    return d, x, u


def test_null_prediction_is_the_unfiltered_bf16_patch():
    donor, live, u = inputs()
    edited, stats = exp.scaled_swap(live, donor, u, np.zeros_like(live @ u))
    expected = live + exp.STRENGTH * exp.transfer.subspace(donor - live, u)
    assert torch.equal(edited, torch.from_numpy(expected).bfloat16())
    assert stats["relative_gap"] == 0
    assert stats["relative_change"] == 0


def test_rotation_preserves_realized_update_norm():
    donor, live, u = inputs()
    unwanted = ((donor - live) @ u).copy()
    unwanted[:, 4:] = 0
    edited, stats = exp.scaled_swap(live, donor, u, unwanted)
    plain = torch.from_numpy(
        live + exp.STRENGTH * exp.transfer.subspace(donor - live, u)
    ).bfloat16()
    a, b = [
        np.linalg.norm((x.float().numpy() - live).astype(np.float64))
        for x in (edited, plain)
    ]
    assert a == pytest.approx(b, rel=exp.TOLERANCE)
    assert stats["relative_change"] > 0.1
    assert stats["control_sha256"] == exp.model.tensor_hash(plain)
    assert stats["cosine"] < 0.99


def test_no_silent_broadcast_or_zero_direction():
    donor, live, u = inputs()
    raw = (donor - live) @ u
    for invalid in (raw, raw[:1], raw * np.nan):
        with pytest.raises(ValueError):
            exp.scaled_swap(live, donor, u, invalid)


def test_diagnostic_keeps_unprojected_error():
    d, x, u = inputs()
    exact = d @ u - x @ u
    values = exp.diagnose(
        d, np.zeros_like(exact), x, {"pred": exact, "null": exact * 0}, u
    )
    assert values["pred"]["r2_vs_zero"] == 1
    assert 0 < values["pred"]["full_fraction_saved"] < 0.6
    assert values["pred"]["relative_command_error"] == 0
    assert values["null"]["full_fraction_saved"] == 0


def test_recipient_does_not_query_red_target_before_sampling():
    probe = exp.Recipient(None, None)
    probe.original, probe.desired, probe.sigma = "left", "right", 0.9375
    probe.x3 = torch.zeros(1)
    probe.x_hash = exp.model.tensor_hash(probe.x3)
    probe.u = np.eye(2, dtype=np.float32)
    probe.donors = {3: probe.u}
    probe.predictors = {"context": lambda donor, anchor: donor - anchor}

    def forward(x, caption, sigma, write):
        assert not write and caption == "opposite" and sigma == 0.9375
        probe.anchor = np.zeros_like(probe.u)

    probe.prepare(forward, {"left": "opposite"}, None)
    assert np.array_equal(probe.prediction, probe.u)
    probe.prefix = {1: "first", 2: "second"}
    with pytest.raises(ValueError, match="red x3"):
        probe.begin("context", 3, probe.x3, probe.sigma)
    probe.step = 2
    with pytest.raises(ValueError, match="Euler prefix"):
        probe.end(None, "other")
