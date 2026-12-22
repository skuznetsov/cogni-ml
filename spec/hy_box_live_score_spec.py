"""CPU controls for live-target replay scoring."""

from copy import deepcopy

import pytest

import hy_box_live_score as score
from hy_box_context_score_spec import scene


def fixture():
    identity = dict(seed=9017, noise="n", source="red", history="h")
    schedule = dict(
        **identity,
        command="left",
        commands=["left"] * 8,
        injections=[1, 2, 3],
        third_strength=0.875,
    )
    cases = {op: dict(schedule, sha256="8") for op in score.OPS}
    cases["donor"]["command"] = "right"
    inputs = dict.fromkeys(score.OPS, ("n", "c", "s"))
    norm = dict(plain_norm=10.0, measured_norm=10.0, control_sha256="control")
    old = dict(
        seed=9017,
        basis="basis",
        x3="donor_x3",
        donor_states={},
        target="fixed",
        target_command="right",
        euler_prefix={"1": "1", "2": "2"},
        injections={
            "measured": {
                "1": {},
                "2": {},
                "3": {"input_sha256": "input", "injected_sha256": "fixed_update"},
            }
        },
    )
    probe = deepcopy(old)
    probe.update(target="new", fixed_target="fixed", live_x3="2")
    probe["norm_match"] = dict(fixed_injected_sha256="fixed_update")
    probe["injections"]["live"] = probe["injections"].pop("measured")
    arm = dict(
        noise="n",
        commands=["left"] * 8,
        steps=[{"sha256": str(i)} for i in range(1, 9)],
        sha256="8",
    )
    run = dict(**identity, arms={"live": arm})
    return cases, inputs, norm, old, probe, run


def test_live_pairing_and_norm_guard():
    cases, inputs, norm, _, _, _ = fixture()
    live_norm = {**norm, "fixed_norm": norm["measured_norm"]}
    score.check_live(cases, inputs, live_norm, norm, 10.0)
    with pytest.raises(ValueError, match="norm"):
        score.check_live(cases, inputs, live_norm, norm, 10.01)
    for key in ("command", "commands", "injections", "third_strength", "history"):
        changed = deepcopy(cases)
        changed["live"][key] = "different"
        with pytest.raises(ValueError, match="schedule"):
            score.check_live(changed, inputs, norm, norm, 10.0)
    with pytest.raises(ValueError, match="decoder"):
        score.check_live(cases, {**inputs, "live": ("other",)}, norm, norm, 10.0)
    for update in (
        dict(measured_norm=float("nan")),
        dict(measured_norm=11),
        dict(plain_norm=11),
        dict(control_sha256="other"),
    ):
        with pytest.raises(ValueError, match="norm"):
            score.check_live(cases, inputs, {**live_norm, **update}, norm, 10.0)


def test_run_schedule_and_inputs_must_replay():
    run = dict(seed=9017, sigmas=[1, 0.97, 0.9375] + [0] * 6, arms={})
    score.check_runs(run, {**run, "arms": {"live": {}}})
    for update in (dict(seed=123), dict(sigmas=[1] * 9), dict(noise="other")):
        with pytest.raises(ValueError, match="schedule"):
            score.check_runs(run, {**run, **update})


def test_live_target_and_prefix_guards():
    cases, _, _, old, probe, run = fixture()
    score.audit_live(old, probe, run, cases)
    for update in (
        dict(target="fixed"),
        dict(fixed_target="other"),
        dict(live_x3="donor_x3"),
        dict(x3="other"),
        dict(target_command="left"),
        dict(basis="other"),
    ):
        with pytest.raises(ValueError, match="target"):
            score.audit_live(old, {**probe, **update}, run, cases)
    changed = deepcopy(probe)
    changed["injections"]["live"]["3"]["input_sha256"] = "other"
    with pytest.raises(ValueError, match="intervention"):
        score.audit_live(old, changed, run, cases)
    run["arms"]["live"]["steps"][1]["sha256"] = "other"
    with pytest.raises(ValueError, match="prefix"):
        score.audit_live(old, probe, run, cases)
    run["arms"]["live"]["steps"][-1]["sha256"] = "other"
    with pytest.raises(ValueError, match="sample"):
        score.audit_live(old, probe, run, cases)


def test_five_arm_common_windows_and_metrics():
    rows = {
        op: [dict(table_xy=[i + j, 0]) for i in range(30)]
        for j, op in enumerate(score.OPS)
    }
    rows["live"][15]["table_xy"] = None
    result = score.context.matched_motion(rows, ops=score.OPS)
    assert 15 not in result["common_frames"]
    assert result["velocity_end_frames"] == [12, 13, 14, 28, 29]
    sources = {c: scene(c) for c in ("red", "blue")}
    shapes = score.context.templates(sources)
    frames = {
        op: [sources["blue" if op == "donor" else "red"]] * 20 for op in score.OPS
    }
    report = score.context.compare(
        dict.fromkeys(score.OPS, {}), frames, sources, shapes, score.OPS
    )
    assert report["operations"]["live"]["summary"]["intact_on_valid"] == 20
    assert report["matched_motion"]["operations"]["live"]["velocity_rmse_px_s"] == 0
