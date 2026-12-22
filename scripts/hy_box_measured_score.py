"""Score the four-arm matched-norm measured-target replay on CPU.

The previous run supplies all references and the three baseline arms. The
new run supplies only the measured arm. Recheck the target and prefix against
the blind diagnostic before accepting a decoded result.
"""

import argparse
import json
from pathlib import Path

import numpy as np

import hy_box_context_score as context
import hy_box_marked_score as base

OPS = (*context.OPS, "measured")


def read_arm(root, seed, op, records):
    folder = root / f"seed{seed}" / op
    color = "blue" if op == "donor" else "red"
    case, frames = base.read_case(folder, color, records)
    receipt = json.loads((folder / "decoded" / "hashes.json").read_text())
    inputs = tuple(receipt["hashes"][k] for k in ("noise", "cos", "sin"))
    return case, frames, inputs


def check_measured(cases, inputs, norm):
    if set(cases) != set(OPS) or set(inputs) != set(OPS):
        raise ValueError("Incomplete measured experiment")
    if len(set(inputs.values())) != 1:
        raise ValueError("Inconsistent decoder inputs")
    plain, measured = cases["plain"], cases["measured"]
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
        if (
            measured.get(key) != plain.get(key)
            or key not in measured
            or key not in plain
        ):
            raise ValueError(f"Measured schedule mismatch: {key}")
    p, m = norm["plain_norm"], norm["measured_norm"]
    if not (0 < p < np.inf and 0 < m < np.inf):
        raise ValueError("Invalid measured norm")
    if abs(m / p - 1) > 1e-4:
        raise ValueError("Unmatched measured norm")


def audit_replay(old, probe, run, cases):
    case = cases["measured"]
    arm = run["arms"]["measured"]
    keys = ("seed", "basis", "x3", "donor_states", "target", "euler_prefix")
    if (
        any(old[key] != probe[key] for key in keys)
        or probe["target_command"] != cases["donor"]["command"]
        or any(case[k] != run[k] for k in ("seed", "noise", "source", "history"))
        or arm["noise"] != case["noise"]
        or arm["commands"] != case["commands"]
        or len(arm["steps"]) != 8
        or arm["steps"][-1]["sha256"] != case["sha256"]
        or arm["sha256"] != case["sha256"]
    ):
        raise ValueError("Measured target or sample did not replay")
    plain = old["injections"]["plain"]
    measured = probe["injections"]["measured"]
    for i in (1, 2):
        if (
            measured[str(i)] != plain[str(i)]
            or arm["steps"][i - 1]["sha256"] != old["euler_prefix"][str(i)]
        ):
            raise ValueError("Changed measured prefix")
    base_norm, norm = old["norm_match"], probe["norm_match"]
    if (
        measured["3"]["input_sha256"] != plain["3"]["input_sha256"]
        or norm["control_sha256"] != base_norm["control_sha256"]
        or norm["plain_norm"] != base_norm["plain_norm"]
        or abs(norm["measured_norm"] / base_norm["context_norm"] - 1) > 1e-4
    ):
        raise ValueError("Unpaired measured intervention")


def score_seed(previous, new, seed, sources, records, shapes):
    cases, frames, inputs = {}, {}, {}
    for op in OPS:
        root = new if op == "measured" else previous
        cases[op], frames[op], inputs[op] = read_arm(root, seed, op, records)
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
    folder = new / "red" / f"seed{seed}"
    probe = json.loads((folder / "probe.json").read_text())
    norm = probe["norm_match"]
    check_measured(cases, inputs, norm)
    audit_replay(old_probe, probe, json.loads((folder / "run.json").read_text()), cases)
    return dict(
        seed=seed,
        norm_match=old_norm,
        measured_norm_match=norm,
        state_diagnostics=old_probe["shifted"],
        **context.compare(cases, frames, sources, shapes, OPS),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("previous", type=Path)
    parser.add_argument("new", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(context.SEEDS))
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or not set(args.seeds) <= set(
        context.SEEDS
    ):
        parser.error("Expected distinct supported seeds")
    if args.previous.resolve() == args.new.resolve():
        parser.error("Previous and new roots must differ")
    sources, records = base.read_sources(args.previous)
    shapes = context.templates(sources)
    for seed in args.seeds:
        report = score_seed(args.previous, args.new, seed, sources, records, shapes)
        (args.new / f"seed{seed}" / "measured_measurements.json").write_text(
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
