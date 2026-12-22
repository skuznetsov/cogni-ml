"""Score the five-arm live-target replay on CPU."""

import argparse
import json
from pathlib import Path

import numpy as np

import hy_box_context_score as context
import hy_box_measured_score as measured
import hy_box_marked_score as base

OPS = (*measured.OPS, "live")


def check_runs(*runs):
    """Require identical rollout inputs and schedules across red runs."""
    metadata = [{k: v for k, v in run.items() if k != "arms"} for run in runs]
    if any(record != metadata[0] for record in metadata[1:]):
        raise ValueError("Changed red rollout inputs or schedule")
    sigmas = metadata[0]["sigmas"]
    if len(sigmas) != 9 or sigmas[2] != 0.9375:
        raise ValueError("Unexpected red schedule")


def check_live(cases, inputs, norm, fixed_norm, context_norm):
    if set(cases) != set(OPS) or set(inputs) != set(OPS):
        raise ValueError("Incomplete live experiment")
    if len(set(inputs.values())) != 1:
        raise ValueError("Inconsistent decoder inputs")
    fixed, live = cases["measured"], cases["live"]
    for key in (
        "seed",
        "noise",
        "source",
        "history",
        "command",
        "commands",
        "injections",
        "third_strength",
    ):
        if key not in fixed or key not in live or fixed[key] != live[key]:
            raise ValueError(f"Live schedule mismatch: {key}")
    p, m = norm["plain_norm"], norm["measured_norm"]
    if not (0 < p < np.inf and 0 < m < np.inf):
        raise ValueError("Invalid live norm")
    if (
        norm["control_sha256"] != fixed_norm["control_sha256"]
        or p != fixed_norm["plain_norm"]
        or abs(m / p - 1) > 1e-4
        or not 0 < fixed_norm["measured_norm"] < np.inf
        or abs(m / fixed_norm["measured_norm"] - 1) > 1e-4
        or not 0 < context_norm < np.inf
        or abs(m / context_norm - 1) > 1e-4
        or norm["fixed_norm"] != fixed_norm["measured_norm"]
    ):
        raise ValueError("Unmatched live norm")


def audit_live(old, probe, run, cases):
    """Bind the live target to the replayed red prefix and the fixed target."""
    case = cases["live"]
    arm = run["arms"]["live"]
    keys = ("seed", "basis", "x3", "donor_states", "euler_prefix")
    if (
        any(old[key] != probe[key] for key in keys)
        or probe["fixed_target"] != old["target"]
        or probe["target"] == probe["fixed_target"]
        or probe["target_command"] != old["target_command"]
        or probe["target_command"] != cases["donor"]["command"]
        or probe["live_x3"] != probe["euler_prefix"]["2"]
        or probe["live_x3"] == probe["x3"]
        or probe["norm_match"]["fixed_injected_sha256"]
        != old["injections"]["measured"]["3"]["injected_sha256"]
        or any(case[k] != run[k] for k in ("seed", "noise", "source", "history"))
        or arm["noise"] != case["noise"]
        or arm["commands"] != case["commands"]
        or len(arm["steps"]) != 8
        or arm["steps"][-1]["sha256"] != case["sha256"]
        or arm["sha256"] != case["sha256"]
    ):
        raise ValueError("Live target or sample did not replay")
    fixed, live = old["injections"]["measured"], probe["injections"]["live"]
    for i in (1, 2):
        if (
            live[str(i)] != fixed[str(i)]
            or arm["steps"][i - 1]["sha256"] != probe["euler_prefix"][str(i)]
        ):
            raise ValueError("Changed live prefix")
    if live["3"]["input_sha256"] != fixed["3"]["input_sha256"]:
        raise ValueError("Unpaired live intervention")


def score_seed(previous, fixed, new, seed, sources, records, shapes):
    cases, frames, inputs = {}, {}, {}
    for op in OPS:
        root = new if op == "live" else fixed if op == "measured" else previous
        cases[op], frames[op], inputs[op] = measured.read_arm(root, seed, op, records)
    context.check_pairing(
        seed,
        {op: cases[op] for op in context.OPS},
        {op: inputs[op] for op in context.OPS},
    )
    old_folder = previous / "red" / f"seed{seed}"
    old_probe = json.loads((old_folder / "probe.json").read_text())
    old_norm = context.audit_intervention(
        old_probe,
        json.loads((previous / "blue" / f"seed{seed}" / "run.json").read_text()),
        json.loads((old_folder / "run.json").read_text()),
        {op: cases[op] for op in context.OPS},
    )
    folder = fixed / "red" / f"seed{seed}"
    fixed_probe = json.loads((folder / "probe.json").read_text())
    fixed_run = json.loads((folder / "run.json").read_text())
    fixed_norm = fixed_probe["norm_match"]
    measured.check_measured(
        {op: cases[op] for op in measured.OPS},
        {op: inputs[op] for op in measured.OPS},
        fixed_norm,
    )
    measured.audit_replay(old_probe, fixed_probe, fixed_run, cases)
    folder = new / "red" / f"seed{seed}"
    probe = json.loads((folder / "probe.json").read_text())
    live_run = json.loads((folder / "run.json").read_text())
    check_runs(json.loads((old_folder / "run.json").read_text()), fixed_run, live_run)
    norm = probe["norm_match"]
    check_live(cases, inputs, norm, fixed_norm, old_norm["context_norm"])
    audit_live(fixed_probe, probe, live_run, cases)
    return dict(
        seed=seed,
        norm_match=old_norm,
        measured_norm_match=fixed_norm,
        live_norm_match=norm,
        state_diagnostics=old_probe["shifted"],
        **context.compare(cases, frames, sources, shapes, OPS),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("previous", "fixed", "new"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(context.SEEDS))
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or not set(args.seeds) <= set(
        context.SEEDS
    ):
        parser.error("Expected distinct supported seeds")
    if len({p.resolve() for p in (args.previous, args.fixed, args.new)}) != 3:
        parser.error("Experiment roots must differ")
    sources, records = base.read_sources(args.previous)
    shapes = context.templates(sources)
    for seed in args.seeds:
        report = score_seed(
            args.previous, args.fixed, args.new, seed, sources, records, shapes
        )
        (args.new / f"seed{seed}" / "live_measurements.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n"
        )
        print(
            json.dumps(
                dict(
                    seed=seed,
                    summaries={op: report["operations"][op]["summary"] for op in OPS},
                ),
                allow_nan=False,
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
