"""Falsifiers for the fixed-x3 measured substitution."""

import numpy as np
import pytest
import torch

import hy_box_measured as exp


def test_measured_direction_is_red_and_strength_comes_from_plain():
    rng = np.random.default_rng(339)
    live = np.zeros((1024, 8), dtype=np.float32)
    u = np.eye(8, dtype=np.float32)[:, :4]
    donor, target = live.copy(), live.copy()
    donor[:, 0] = rng.uniform(0.5, 1.5, len(live))
    target[:, 1] = donor[:, 0] * 0.5
    target[:, -1] = 100
    edit, stats = exp.measured_swap(live, donor, target, u)
    # Orthogonal donor and measured directions. The donor axis and the
    # off-basis red signal must both vanish, even with a large gain.
    expected = torch.from_numpy(donor[:, 0] * 0.875).bfloat16()
    assert torch.equal(edit[:, 1], expected)
    assert torch.count_nonzero(edit) == len(live)
    assert stats["cosine"] == 0
    assert stats["gain"] == pytest.approx(1.75)
    assert stats["measured_norm"] == stats["plain_norm"]
    assert stats["direction_error"] == 0


def test_measured_rejects_empty_broadcast_and_nonfinite_targets():
    x = np.zeros((4, 3), np.float32)
    u = np.eye(3, dtype=np.float32)[:, :2]
    target = x.copy()
    target[:, 2] = 1
    for bad in (target, x[:1], x * np.nan):
        with pytest.raises(ValueError):
            exp.measured_swap(x, x + 1, bad, u)


def test_target_query_uses_fixed_donor_x_and_red_cache_before_sampling():
    probe = exp.Measured(None, None, None)
    probe.x3 = torch.ones(1)
    probe.x_hash = exp.model.tensor_hash(probe.x3)
    probe.sigma, probe.desired = 0.9375, "right"
    probe.old, probe.stats = {"target": "blind"}, {}

    def forward(x, caption, sigma, write):
        assert x is probe.x3 and not write
        assert caption == "desired" and sigma == 0.9375
        assert probe.name == "target" and probe.step == 3
        probe.truth = np.ones((3, 4))
        probe.stats["target"] = "blind"

    probe.prepare(forward, {"right": "desired"}, torch.zeros(1))
    assert probe.stats["target_command"] == "right"
    probe.old["target"] = "anchor"
    with pytest.raises(ValueError, match="blind diagnostic"):
        probe.prepare(forward, {"right": "desired"}, None)


def test_both_rounded_controls_must_match():
    old = dict(
        norm_match=dict(plain_norm=10, context_norm=10.0009, control_sha256="plain"),
        injections={"plain": {"3": {"injected_sha256": "plain"}}},
    )
    stats = dict(plain_norm=10, measured_norm=10.0001, control_sha256="plain")
    exp.check_match(stats, old)
    for change in (
        dict(measured_norm=9.9991),
        dict(control_sha256="wrong"),
        dict(measured_norm=np.nan),
        dict(plain_norm=9.9999),
    ):
        with pytest.raises(ValueError, match="BF16"):
            exp.check_match({**stats, **change}, old)


def test_same_noise_is_not_sufficient_for_replay():
    old = dict(noise="n", history="original", sigmas=[1, 0.5, 0], arms={})
    exp.same_inputs(old, dict(old, arms={"new": {}}))
    for change in (dict(history="new"), dict(sigmas=[1, 0.4, 0])):
        with pytest.raises(ValueError, match="inputs"):
            exp.same_inputs(old, {**old, **change})
