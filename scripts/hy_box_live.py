"""Read the desired red command on the recipient's actual step-three latent."""

import argparse
from pathlib import Path

import numpy as np

import hy_box_measured as fixed
from hy_box_measured import context, measured_swap, model, read, transfer


def compare_updates(live, replay, edited, control, stats):
    """Compare realized changes, including the BF16 rounding of the common input."""
    old = control["norm_match"]["measured_norm"]
    new = stats["measured_norm"]
    if (
        model.tensor_hash(replay)
        != control["injections"]["measured"]["3"]["injected_sha256"]
        or not 0 < old < np.inf
        or not 0 < new < np.inf
        or abs(new / old - 1) > context.TOLERANCE
    ):
        raise ValueError("Changed fixed replay or unmatched live norm")
    a, b = (t.float().numpy() - live for t in (replay, edited))
    if context.norm(a) != old or context.norm(b) != new:
        raise ValueError("Inconsistent realized norms")
    return dict(
        fixed_norm=old,
        fixed_cosine=float((a * b).sum(dtype=np.float64) / (old * new)),
        relative_to_fixed=context.norm(b - a) / old,
        fixed_injected_sha256=model.tensor_hash(replay),
    )


class Live(fixed.Measured):
    arm = "live"

    def __init__(self, root, basis_root, previous, measured):
        super().__init__(root, basis_root, previous)
        self.measured = measured

    def start(self, seed, dest, receipt):
        plan = super().start(seed, dest, receipt)
        saved = self.measured / "red" / dest.name
        fixed.same_inputs(read(saved / "run.json"), receipt)
        self.control = read(saved / "probe.json")
        for key in ("seed", "basis", "x3", "donor_states", "target", "euler_prefix"):
            if self.control[key] != self.old[key]:
                raise ValueError(f"Changed fixed control: {key}")
        return plan

    def prepare(self, forward, captions, initial):
        # Replay the fixed query as a positive control. Do not reuse it as the
        # live target if the second query never reaches the intervention hook.
        super().prepare(forward, captions, initial)
        self.fixed_truth, self.truth = self.truth, None
        self.stats["fixed_target"] = self.stats.pop("target")
        self.forward, self.caption = forward, captions[self.desired]

    def begin(self, name, step, x, sigma):
        super().begin(name, step, x, sigma)
        if step != 3:
            return
        digest = self.prefix[2]
        if (
            name != self.arm
            or digest == self.x_hash
            or digest != self.old["euler_prefix"]["2"]
        ):
            raise ValueError("Expected the live red x3")
        self.name = "target"
        try:
            self.forward(x, self.caption, sigma, False)
        finally:
            self.name = name
            del self.forward, self.caption
        if model.tensor_hash(x) != digest:
            raise ValueError("Diagnostic changed the live latent")
        if self.truth is None or self.stats.get("target") in (
            None,
            self.stats["fixed_target"],
        ):
            raise ValueError("Missing or indistinguishable live target")
        self.stats["live_x3"] = digest

    def swap(self, live):
        replay, _ = measured_swap(live, self.donors[3], self.fixed_truth, self.u)
        edited, stats = super().swap(live)
        stats.update(compare_updates(live, replay, edited, self.control, stats))
        return edited, stats


def run(basis_root, previous, measured, root, seeds):
    if len({p.resolve() for p in (basis_root, previous, measured, root)}) != 4:
        raise ValueError("Use separate input and output roots")
    out = root / "red"
    out.mkdir(parents=True, exist_ok=True)
    probe = Live(root, basis_root, previous, measured)
    model.run(previous / "red", seeds, output=out, probe=probe)
    for seed in seeds:
        case = root / f"seed{seed}"
        case.mkdir()
        transfer.publish_run(
            out / case.name,
            case,
            seed,
            "red",
            injections={probe.arm: (1, 2, 3)},
            third_strengths={probe.arm: context.STRENGTH},
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for path in ("basis_root", "previous", "measured", "root"):
        parser.add_argument(path, type=Path)
    parser.add_argument(
        "--seeds", nargs="+", type=int, choices=model.SEEDS, default=model.SEEDS
    )
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("Expected distinct seeds")
    run(args.basis_root, args.previous, args.measured, args.root, args.seeds)
