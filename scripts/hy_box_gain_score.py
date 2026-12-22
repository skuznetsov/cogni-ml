"""Score the paired third-step gain experiment on CPU."""

import argparse
import json
from pathlib import Path

import numpy as np

import hy_box_context_score as context
import hy_box_live_score as live
import hy_box_marked_score as base
import hy_box_measured_score as measured

OPS = ("donor", "zero", "unit", "live")
RED = OPS[1:]


def read(path):
    return json.loads(path.read_text())


def check_cases(seed, cases, inputs):
    if set(cases) != set(OPS) or set(inputs) != set(OPS):
        raise ValueError("Incomplete gain experiment")
    if len(set(inputs.values())) != 1:
        raise ValueError("Inconsistent decoder inputs")
    donor, zero, unit, ref = (cases[op] for op in OPS)
    if (
        donor["seed"] != seed
        or donor["command"] != ("right" if seed == 9017 else "left")
        or donor["command"] == ref["command"]
        or donor["history"] == ref["history"]
        or donor["noise"] != ref["noise"]
        or "commands" in donor
        or "injections" in donor
    ):
        raise ValueError("Invalid donor pairing")
    for op, case, steps, strength in (
        ("zero", zero, [1, 2], 0.0),
        ("unit", unit, [1, 2, 3], 1.0),
        ("live", ref, [1, 2, 3], 0.875),
    ):
        if (
            any(
                case[k] != ref[k]
                for k in ("seed", "noise", "source", "history", "command")
            )
            or case["seed"] != seed
            or case["commands"] != [ref["command"]] * 8
            or case["injections"] != steps
            or case["third_strength"] != strength
        ):
            raise ValueError(f"Invalid gain schedule: {op}")


def audit(previous, reference, probe, runs, cases):
    """Bind the new trajectories to the reference target and common input."""
    if any(
        previous[k] != reference[k]
        for k in ("seed", "basis", "x3", "donor_states", "euler_prefix")
    ):
        raise ValueError("Changed reference probe")
    if (
        any(
            probe[k] != reference[k]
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
        )
        or probe["seed"] != cases["live"]["seed"]
        or probe["fixed_target"] != reference["fixed_target"]
        or reference["fixed_target"] != previous["target"]
        or reference["target"] == reference["fixed_target"]
        or reference["live_x3"] != reference["euler_prefix"]["2"]
        or reference["live_x3"] == reference["x3"]
        or probe["target_command"] != cases["donor"]["command"]
    ):
        raise ValueError("Changed live target or direction")
    n = reference["norm_match"]
    match = probe["matched"]
    refedit = reference["injections"]["live"]
    if (
        match
        != dict(
            gain=n["gain"],
            norm=n["measured_norm"],
            injected_sha256=refedit["3"]["injected_sha256"],
        )
        or not 1 < n["gain"] < np.inf
        or not 0 < n["measured_norm"] < np.inf
        or not 0 < n["plain_norm"] < np.inf
        or abs(n["measured_norm"] / n["plain_norm"] - 1) > 1e-4
        or n["control_sha256"]
        != previous["injections"]["plain"]["3"]["injected_sha256"]
        or refedit["3"]["input_sha256"]
        != previous["injections"]["plain"]["3"]["input_sha256"]
    ):
        raise ValueError("Unmatched reference update")
    if set(probe["injections"]) != {"zero", "unit"} or set(probe["updates"]) != {
        "zero",
        "unit",
    }:
        raise ValueError("Incomplete gain probes")
    for op in RED:
        run = runs[op]
        arm = run["arms"][op]
        case = cases[op]
        if (
            any(run[k] != case[k] for k in ("seed", "noise", "source", "history"))
            or arm["noise"] != case["noise"]
            or arm["commands"] != case["commands"]
            or len(arm["steps"]) != 8
            or arm["steps"][-1]["sha256"] != case["sha256"]
            or arm["sha256"] != case["sha256"]
        ):
            raise ValueError(f"Unmatched decoded trajectory: {op}")
        edits = refedit if op == "live" else probe["injections"][op]
        if set(edits) != {"1", "2", "3"}:
            raise ValueError("Incomplete gain injection")
        for i in (1, 2):
            if (
                edits[str(i)] != previous["injections"]["plain"][str(i)]
                or arm["steps"][i - 1]["sha256"] != probe["euler_prefix"][str(i)]
            ):
                raise ValueError("Changed gain prefix")
        if edits["3"]["input_sha256"] != refedit["3"]["input_sha256"]:
            raise ValueError("Unpaired gain input")
    zero = probe["injections"]["zero"]["3"]
    if (
        zero["input_sha256"] != zero["injected_sha256"]
        or probe["updates"]["zero"] != dict(gain=0.0, norm=0.0)
        or probe["updates"]["unit"]["gain"] != 1.0
        or not 0 < probe["updates"]["unit"]["norm"] < match["norm"]
        or probe["injections"]["unit"]["3"]["injected_sha256"]
        == zero["injected_sha256"]
        or probe["injections"]["unit"]["3"]["injected_sha256"]
        == match["injected_sha256"]
    ):
        raise ValueError("Invalid gain update")
    return dict(zero=0.0, unit=1.0, live=match["gain"]), dict(
        zero=0.0, unit=probe["updates"]["unit"]["norm"], live=match["norm"]
    )


def score_seed(previous, reference, new, seed, sources, records, shapes):
    cases, frames, inputs = {}, {}, {}
    for op in OPS:
        root = previous if op == "donor" else reference if op == "live" else new
        cases[op], frames[op], inputs[op] = measured.read_arm(root, seed, op, records)
    check_cases(seed, cases, inputs)
    folders = [root / "red" / f"seed{seed}" for root in (previous, reference, new)]
    runs = [read(folder / "run.json") for folder in folders]
    live.check_runs(*runs)
    old, ref, probe = (read(folder / "probe.json") for folder in folders)
    blue = read(previous / "blue" / f"seed{seed}" / "run.json")
    original_cases, original_inputs = {}, {}
    for op in context.OPS:
        original_cases[op], _, original_inputs[op] = measured.read_arm(
            previous, seed, op, records
        )
    context.check_pairing(seed, original_cases, original_inputs)
    if original_inputs["donor"] != inputs["donor"]:
        raise ValueError("Changed decoder inputs across runs")
    context.audit_intervention(old, blue, runs[0], original_cases)
    gains, norms = audit(
        old, ref, probe, dict(zero=runs[2], unit=runs[2], live=runs[1]), cases
    )
    return dict(
        seed=seed,
        gains=gains,
        norms=norms,
        **context.compare(cases, frames, sources, shapes, OPS),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("previous", "live", "new"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(context.SEEDS))
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or not set(args.seeds) <= set(
        context.SEEDS
    ):
        parser.error("Expected distinct supported seeds")
    if len({p.resolve() for p in (args.previous, args.live, args.new)}) != 3:
        parser.error("Experiment roots must differ")
    sources, records = base.read_sources(args.previous)
    shapes = context.templates(sources)
    for seed in args.seeds:
        report = score_seed(
            args.previous, args.live, args.new, seed, sources, records, shapes
        )
        (args.new / f"seed{seed}" / "gain_measurements.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n"
        )
        print(
            json.dumps(
                dict(
                    seed=seed,
                    gains=report["gains"],
                    norms=report["norms"],
                    summaries={op: report["operations"][op]["summary"] for op in OPS},
                ),
                allow_nan=False,
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
