"""CPU controls for the paired gain scorer."""

from copy import deepcopy
import json

import pytest

import hy_box_gain_score as score
from hy_box_context_score_spec import scene


def fixture():
    identity = dict(seed=9017, noise="n", source="red", history="h")
    schedule = dict(
        command="left",
        commands=["left"] * 8,
        injections=[1, 2, 3],
        third_strength=0.875,
    )
    cases = {op: dict(**identity, **schedule, sha256="8") for op in score.RED}
    cases["zero"].update(injections=[1, 2], third_strength=0.0)
    cases["unit"].update(third_strength=1.0)
    cases["donor"] = dict(
        seed=9017, noise="n", source="blue", history="b", command="right"
    )
    inputs = dict.fromkeys(score.OPS, ("n", "c", "s"))
    prefix = {
        "1": dict(input_sha256="i1", injected_sha256="j1"),
        "2": dict(input_sha256="i2", injected_sha256="j2"),
    }
    old = dict(
        seed=9017,
        basis="b",
        x3="x",
        donor_states={},
        target="fixed",
        euler_prefix={"1": "1", "2": "2"},
        injections={
            "plain": {**prefix, "3": dict(input_sha256="i3", injected_sha256="control")}
        },
    )
    ref = dict(
        **{k: old[k] for k in ("seed", "basis", "x3", "donor_states", "euler_prefix")},
        fixed_target="fixed",
        target="live_target",
        target_command="right",
        live_x3="2",
        norm_match=dict(
            gain=2.0, measured_norm=10.0, plain_norm=10.0, control_sha256="control"
        ),
        injections={
            "live": {
                **deepcopy(prefix),
                "3": dict(input_sha256="i3", injected_sha256="live"),
            }
        }
    )
    probe = {
        k: deepcopy(ref[k])
        for k in (
            "seed",
            "basis",
            "x3",
            "donor_states",
            "live_x3",
            "target",
            "target_command",
            "euler_prefix",
        )
    }
    probe.update(
        fixed_target="fixed",
        matched=dict(gain=2.0, norm=10.0, injected_sha256="live"),
        updates=dict(zero=dict(gain=0.0, norm=0.0), unit=dict(gain=1.0, norm=5.0)),
        injections={
            op: {**deepcopy(prefix), "3": dict(input_sha256="i3", injected_sha256=out)}
            for op, out in (("zero", "i3"), ("unit", "unit"))
        },
    )
    runs = {}
    for op in score.RED:
        arm = dict(
            noise="n",
            commands=["left"] * 8,
            sha256="8",
            steps=[dict(sha256=str(i)) for i in range(1, 9)],
        )
        runs[op] = dict(**identity, arms={op: arm})
    return cases, inputs, old, ref, probe, runs


def test_pairing_and_gain_report():
    cases, inputs, old, ref, probe, runs = fixture()
    score.check_cases(9017, cases, inputs)
    gains, norms = score.audit(old, ref, probe, runs, cases)
    assert gains == dict(zero=0.0, unit=1.0, live=2.0)
    assert norms == dict(zero=0.0, unit=5.0, live=10.0)
    for key in (
        "noise",
        "source",
        "history",
        "command",
        "commands",
        "injections",
        "third_strength",
    ):
        changed = deepcopy(cases)
        changed["unit"][key] = "wrong"
        with pytest.raises(ValueError):
            score.check_cases(9017, changed, inputs)
    with pytest.raises(ValueError, match="decoder"):
        score.check_cases(9017, cases, {**inputs, "unit": ("bad",)})


def test_target_prefix_update_and_sample_guards():
    cases, _, old, ref, probe, runs = fixture()
    with pytest.raises(ValueError):
        score.audit(old, ref, {**probe, "fixed_target": "wrong"}, runs, cases)
    changed = deepcopy(probe)
    changed["injections"]["unit"]["3"]["injected_sha256"] = "live"
    with pytest.raises(ValueError):
        score.audit(old, ref, changed, runs, cases)
    for key in (
        "seed",
        "basis",
        "x3",
        "donor_states",
        "live_x3",
        "target",
        "target_command",
        "euler_prefix",
    ):
        with pytest.raises(ValueError):
            score.audit(old, ref, {**probe, key: "wrong"}, runs, cases)
    for key in ("gain", "norm", "injected_sha256"):
        changed = deepcopy(probe)
        changed["matched"][key] = "wrong"
        with pytest.raises(ValueError):
            score.audit(old, ref, changed, runs, cases)
    for op, step, key in (
        ("unit", "1", "input_sha256"),
        ("unit", "3", "input_sha256"),
        ("zero", "3", "injected_sha256"),
    ):
        changed = deepcopy(probe)
        changed["injections"][op][step][key] = "wrong"
        with pytest.raises(ValueError):
            score.audit(old, ref, changed, runs, cases)
    changed = deepcopy(probe)
    changed["updates"]["unit"]["norm"] = float("nan")
    with pytest.raises(ValueError):
        score.audit(old, ref, changed, runs, cases)
    for step in (1, 8):
        changed = deepcopy(runs)
        changed["unit"]["arms"]["unit"]["steps"][step - 1]["sha256"] = "wrong"
        with pytest.raises(ValueError):
            score.audit(old, ref, probe, changed, cases)


def test_common_metrics_include_print_and_body():
    sources = {c: scene(c) for c in ("red", "blue")}
    shapes = score.context.templates(sources)
    frames = {
        op: [sources["blue" if op == "donor" else "red"]] * 20 for op in score.OPS
    }
    report = score.context.compare(
        dict.fromkeys(score.OPS, {}), frames, sources, shapes, score.OPS
    )
    for key in ("matched_motion", "matched_print_motion"):
        assert report[key]["operations"]["unit"]["velocity_rmse_px_s"] == 0
    assert report["operations"]["unit"]["summary"]["intact_on_valid"] == 20
    json.dumps(report, allow_nan=False)


def test_run_schedule_guard():
    run = dict(seed=9017, sigmas=[1, 0.97, 0.9375] + [0] * 6, arms={})
    score.live.check_runs(run, {**run, "arms": {"unit": {}}})
    with pytest.raises(ValueError):
        score.live.check_runs(run, {**run, "seed": 123})
