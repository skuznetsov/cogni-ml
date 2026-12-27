"""Fit and replay inline Q4_K / Gaussian P4 groups on two-pass Dory2 FFN up.

Only standalone Metal tools load the trial. Train on activation energy,
select on full FFN outputs, and report a separate test split.
"""
from hashlib import sha256

import numpy as np

import lut8_down
from lut8_replace import run_trials, trial_parser
from lut8_select import gate_scores, score_cases


def importance(train, visits):
    x = np.concatenate([a[:, i] for i, _ in visits for a in train.values()])
    energy = np.mean(np.square(x, dtype="f8"), axis=0)
    if not 0 < energy.mean() < np.inf:
        raise ValueError("invalid FFN input energy")
    return .5 + .5*energy/energy.mean()


def admit(values, expected, min_ffn_gain):
    """Select a physical matrix only when both splits justify the extra bytes."""
    if not 0 <= min_ffn_gain < 1:
        raise ValueError("expected 0 <= min_ffn_gain < 1")
    for split in ("select", "audit"):
        keys = expected[split]
        cases = {k: values[k] for k in keys}
        if not gate_scores(cases, keys)["accepted"]:
            return False
        if min_ffn_gain:
            for case in cases.values():
                base = case["base_relative_l2"]
                if base == 0 or case["lut_relative_l2"] > (1-min_ffn_gain)*base:
                    return False
    return True


def score(splits, visits, weights, candidate, *, min_ffn_gain=0.):
    up, base, down, native = weights
    cases, expected = {}, {}
    for split in ("select", "audit", "test"):
        expected[split] = [(name, v) for name in splits[split] for _, v in visits]
        for name, xs in splits[split].items():
            for i, v in visits:
                cases[name, v] = xs[:, i]
    values = score_cases(cases, up_bf=up, down_bf=down, up_q4=base,
                         down_q4=native, up_decoded=candidate)
    accepted = admit(values, expected, min_ffn_gain)
    report = [dict(split=split, prompt=name, visit=v,
                   base=values[name, v]["base_relative_l2"],
                   mixed=values[name, v]["lut_relative_l2"])
              for split, keys in expected.items() for name, v in keys]
    return accepted, report


def trial(physical, layout, splits, weights, args):
    import lut8_g32 as g32

    up, base, _, _ = weights
    desc = next(d for d in layout["up"] if d["physical"] == physical)
    with args.base.open("rb") as f:
        f.seek(desc["offset"])
        raw = f.read(desc["bytes"])
    if not np.array_equal(lut8_down.decode(raw, "Q4_K", base.shape), base):
        raise ValueError("Q4_K data disagrees with the Crystal reader")
    visits = [(i, v) for i, (p, v) in enumerate(layout["visits"]) if p == physical]
    energy = importance(splits["train"], visits)
    data = g32.fit(raw, up, energy, margin=args.margin)
    if len(data) != len(raw):
        raise ValueError("unexpected group payload size")
    changed = g32.mask(data)
    decoded = g32.decode(data)
    # Check the candidate after packing. A bad tag or a shared header edit
    # must not change any group retained in its original linear format.
    for start in range(0, len(base), 256):
        sl = slice(start, start+256)
        linear = base[sl].reshape(-1, 32)
        mixed = decoded[sl].reshape(-1, 32)
        switched = changed[sl].reshape(-1)
        if not np.array_equal(linear[~switched], mixed[~switched]):
            raise ValueError("linear group changed")
        teacher = up[sl].astype("f8")

        def error(matrix):
            return (((matrix[sl]-teacher)**2)*energy).reshape(-1, 32).sum(axis=1)

        if not np.all(error(decoded)[switched] < (1-args.margin)*error(base)[switched]):
            raise ValueError("switched group missed its weighted loss target")
    selected, scores = score(splits, visits, weights, decoded, min_ffn_gain=args.min_ffn_gain)
    with (args.output / f"{physical}.g32").open("xb") as f:
        f.write(data)
    return dict(physical=physical, visits=[v for _, v in visits], selected=selected,
                digest=sha256(data).hexdigest(), size=len(data), groups=changed.size,
                switched=int(changed.sum()), tagged=int(changed.any(axis=-1).sum()),
                scores=scores)


def run(args):
    if not 0 <= args.margin < 1:
        raise ValueError("expected 0 <= margin < 1")
    if not 0 <= args.min_ffn_gain < 1:
        raise ValueError("expected 0 <= min_ffn_gain < 1")

    def fit(p, layout, splits, weights):
        return trial(p, layout, splits, weights, args)

    run_trials(args, fit, projection="up", margin=args.margin, min_ffn_gain=args.min_ffn_gain)


if __name__ == "__main__":
    parser = trial_parser(__doc__, library=False)
    parser.add_argument("--margin", type=float, default=0.,
                        help="minimum fractional drop in weighted group squared error")
    parser.add_argument("--min-ffn-gain", type=float, default=0.,
                        help="minimum fractional drop in output L2 on each select and audit visit")
    run(parser.parse_args())
