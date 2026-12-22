"""CPU controls for measured-target replay scoring."""

import json
from copy import deepcopy

import pytest

import hy_box_measured_score as score
from hy_box_context_score_spec import scene


def test_measured_pairing_and_norm_guard():
    plain = dict(
        seed=9017,
        noise="n",
        source="s",
        history="h",
        command="left",
        commands=["left"] * 8,
        injections=[1, 2, 3],
        third_strength=0.875,
    )
    cases = {op: dict(plain) for op in score.OPS}
    inputs = dict.fromkeys(score.OPS, ("n", "c", "s"))
    norm = dict(plain_norm=100.0, measured_norm=100.001)
    score.check_measured(cases, inputs, norm)
    cases["measured"]["command"] = "right"
    with pytest.raises(ValueError, match="schedule"):
        score.check_measured(cases, inputs, norm)
    cases["measured"]["command"] = "left"
    inputs["measured"] = ("different", "c", "s")
    with pytest.raises(ValueError, match="decoder"):
        score.check_measured(cases, inputs, norm)
    inputs["measured"] = inputs["plain"]
    norm["measured_norm"] = 101.0
    with pytest.raises(ValueError, match="norm"):
        score.check_measured(cases, inputs, norm)


def test_four_arm_common_windows():
    rows = {
        op: [dict(table_xy=[i + j, 0]) for i in range(30)]
        for j, op in enumerate(score.OPS)
    }
    rows["measured"][15]["table_xy"] = None
    result = score.context.matched_motion(rows, ops=score.OPS)
    assert 15 not in result["common_frames"]
    assert result["velocity_end_frames"] == [12, 13, 14, 28, 29]
    assert result["operations"]["measured"]["velocity_rmse_px_s"] == 0


def test_replay_requires_the_same_target_prefix_and_decoded_trajectory():
    identity = dict(seed=9017, noise="n", source="red", history="h")
    arm = dict(
        noise="n",
        commands=["left"] * 8,
        steps=[{"sha256": str(i)} for i in range(1, 9)],
        sha256="8",
    )
    run = dict(**identity, arms={"measured": arm})
    cases = dict(
        donor=dict(command="right"),
        measured=dict(**identity, commands=arm["commands"], sha256="8"),
    )
    edits = {"1": {}, "2": {}, "3": {"input_sha256": "live"}}
    old = dict(
        seed=9017,
        basis="b",
        x3="donor",
        donor_states={},
        target="t",
        euler_prefix={"1": "1", "2": "2"},
        injections={"plain": edits},
        norm_match=dict(plain_norm=10, context_norm=10, control_sha256="p"),
    )
    new = deepcopy(old)
    new["target_command"] = "right"
    new["injections"]["measured"] = new["injections"].pop("plain")
    new["norm_match"]["measured_norm"] = 10.0
    score.audit_replay(old, new, run, cases)
    for key in ("x3", "target", "basis", "target_command"):
        with pytest.raises(ValueError, match="target"):
            score.audit_replay(old, {**new, key: "other"}, run, cases)
    new["injections"]["measured"]["3"]["input_sha256"] = "changed"
    with pytest.raises(ValueError, match="intervention"):
        score.audit_replay(old, new, run, cases)
    arm["steps"][1]["sha256"] = "changed"
    with pytest.raises(ValueError, match="prefix"):
        score.audit_replay(old, new, run, cases)
    arm["steps"][-1]["sha256"] = "wrong"
    with pytest.raises(ValueError, match="sample"):
        score.audit_replay(old, new, run, cases)


def test_arm_report_matches_context_metrics():
    sources = {c: scene(c) for c in ("red", "blue")}
    shapes = score.context.templates(sources)
    frames = {
        op: [sources["blue" if op == "donor" else "red"]] * 20 for op in score.OPS
    }
    report = score.context.compare(
        dict.fromkeys(score.OPS, {}), frames, sources, shapes, score.OPS
    )
    summary = report["operations"]["measured"]["summary"]
    assert summary["intact_on_valid"] == summary["color_on_valid"] == 20
    assert report["matched_motion"]["operations"]["measured"]["velocity_rmse_px_s"] == 0
    json.dumps(report, allow_nan=False)
