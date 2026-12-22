"""Negative controls for the red-x3 block-39 measurement."""

import numpy as np
import pytest
import torch

import hy_box_live as exp


def fixture():
    probe = exp.Live(None, None, None, None)
    red = torch.zeros(1)
    probe.x3 = torch.ones(1)
    probe.x_hash = exp.model.tensor_hash(probe.x3)
    probe.sigma, probe.desired = 0.9375, "right"
    probe.prefix = {2: exp.model.tensor_hash(red)}
    probe.old = {"target": "fixed", "euler_prefix": {"2": probe.prefix[2]}}
    probe.stats = {}
    return probe, red


def test_query_after_step_two_leaves_the_live_trajectory_intact():
    probe, red = fixture()
    seen = []

    def forward(x, caption, sigma, write):
        assert not write and probe.name == "target" and probe.step == 3
        assert caption == "wanted" and sigma == 0.9375
        seen.append(x)
        probe.truth = x.numpy().copy()
        probe.stats["target"] = "fixed" if x is probe.x3 else "new"

    probe.prepare(forward, {"right": "wanted", "left": "original"}, None)
    assert probe.truth is None
    for step in (1, 2, 3, 4):
        probe.begin("live", step, red, 0.9375)
        assert probe.name == "live" and probe.step == step
    assert len(seen) == 2 and seen[0] is probe.x3 and seen[1] is red
    assert probe.stats["live_x3"] == exp.model.tensor_hash(red)
    assert probe.stats["target"] == "new" and probe.stats["fixed_target"] == "fixed"
    assert np.array_equal(probe.truth, red.numpy())


@pytest.mark.parametrize("fault", ["mutate", "skip", "repeat", "blue", "sigma"])
def test_reject_wrong_query_or_leak(fault):
    probe, red = fixture()

    def forward(x, caption, sigma, write):
        if x is probe.x3:
            probe.truth = x.numpy()
            probe.stats["target"] = "fixed"
        elif fault == "mutate":
            x.add_(1)
        elif fault == "repeat":
            probe.truth = probe.fixed_truth
            probe.stats["target"] = "fixed"

    probe.prepare(forward, {"right": 1}, None)
    with pytest.raises(ValueError):
        probe.begin(
            "live",
            3,
            probe.x3 if fault == "blue" else red,
            1 if fault == "sigma" else 0.9375,
        )
    assert probe.name == "live"


def test_compare_actual_rounded_directions_and_reject_stale_control():
    live = np.ones((1, 2), dtype=np.float32)
    old, new = [torch.tensor([x], dtype=torch.bfloat16) for x in ((2, 1), (1, 2))]
    norm = dict(measured_norm=1.0)
    control = dict(
        norm_match=norm,
        injections={"measured": {"3": {"injected_sha256": exp.model.tensor_hash(old)}}},
    )
    stats = exp.compare_updates(live, old, new, control, norm)
    assert stats["fixed_cosine"] == 0
    assert stats["relative_to_fixed"] == pytest.approx(2**0.5)
    for replay, edit, declared in (
        (new, old, norm),
        (old, new * 2, norm),
        (old, new, dict(measured_norm=0.95)),
    ):
        with pytest.raises(ValueError):
            exp.compare_updates(live, replay, edit, control, declared)


def test_live_direction_survives_the_fixed_positive_control():
    probe, _ = fixture()
    x = np.zeros((1024, 4), np.float32)
    donor, fixed, target = [x.copy() for _ in range(3)]
    donor[:, 0] = 1
    fixed[:, 1] = 0.5
    target[:, 2] = 0.25
    probe.donors, probe.u = {3: donor}, np.eye(4, dtype=np.float32)[:, :3]
    probe.fixed_truth, probe.truth = fixed, target
    old, old_stats = exp.measured_swap(x, donor, fixed, probe.u)
    probe.control = dict(
        norm_match=old_stats,
        injections={"measured": {"3": {"injected_sha256": exp.model.tensor_hash(old)}}},
    )
    result, stats = probe.swap(x)
    assert stats["fixed_cosine"] == 0
    assert stats["measured_norm"] == old_stats["measured_norm"]
    assert torch.all(result[:, 2] == 0.875)
    assert torch.count_nonzero(result) == len(x)
