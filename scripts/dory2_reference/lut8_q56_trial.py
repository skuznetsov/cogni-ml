"""Measure adaptive Q5_K down projections with sensitive Q6_K blocks kept verbatim.

Produces diagnostic files for the standalone Metal comparator only.
Training ranks the blocks. Selection and audit choose a per-matrix budget.
"""
from hashlib import sha256
import struct

import numpy as np

import lut8_down
from lut8_replace import evaluate_down, run_trials, trial_parser
from lut8_select import gate_scores

BUDGETS = (4, 12, 24, 36, 48)


def label(n5):
    return "q5" if n5 == 48 else f"mix{n5}"


def choose(cases, expected):
    """Maximize Q5 coverage, requiring no regression and a win on each split."""
    if set(expected) != {"select", "audit"}:
        return 0
    keys = expected["select"] + expected["audit"]
    if len(set(keys)) != len(keys) or set(cases) != set(keys):
        return 0
    for n5 in reversed(BUDGETS):
        for group in expected.values():
            scores = {k: dict(base_relative_l2=cases[k].get("q6"),
                              lut_relative_l2=cases[k].get(label(n5))) for k in group}
            if not gate_scores(scores, group)["accepted"]:
                break
        else:
            return n5
    return 0


def envelope(base, physical, n5, data):
    if n5 not in range(0, 49, 4):
        raise ValueError("invalid Q5_K budget")
    key = bytes.fromhex(base) + struct.pack("<II", physical, n5)
    return b"DORYQ561" + key + sha256(key + data).digest() + data


def restore_columns(q5, q6, ids):
    """Scatter the two independently decoded row streams into original column order."""
    rows, cols = ids.shape
    if (ids.dtype != np.uint8 or not np.all(np.sort(ids, axis=1) == np.arange(cols))
            or any(x.ndim != 2 or len(x) != rows or x.shape[1] % 256 for x in (q5, q6))
            or q5.shape[1]+q6.shape[1] != cols*256):
        raise ValueError("invalid column map or decoded shape")
    out = np.empty((rows, cols, 256), dtype="f4")
    n5 = q5.shape[1] // 256
    for x, which in ((q5, ids[:, :n5]), (q6, ids[:, n5:])):
        out[np.arange(rows)[:, None], which] = x.reshape(rows, which.shape[1], 256)
    return out.reshape(rows, cols*256)


def decode(data, n5, source):
    rows = 3072
    n6 = 48-n5
    end5 = rows*n5*176
    end6 = end5 + rows*n6*210
    ids = np.frombuffer(data, dtype="u1", offset=end6).reshape(rows, 48)
    empty = np.empty((rows, 0), dtype="f4")
    q5 = source.decode(data[:end5], (rows, n5*256)) if n5 else empty
    q6 = lut8_down.decode(data[end5:end6], "Q6_K", (rows, n6*256)) if n6 else empty
    return restore_columns(q5, q6, ids)


def trial(physical, layout, splits, weights, source, args):
    from lut8_q56 import rank_blocks, pack, mix

    up, native_up, teacher, q6 = weights
    desc = next(d for d in layout["down"] if d["physical"] == physical)
    with args.base.open("rb") as f:
        f.seek(desc["offset"])
        raw6 = f.read(desc["bytes"])
    if not np.array_equal(lut8_down.decode(raw6, "Q6_K", teacher.shape), q6):
        raise ValueError("Q6_K base mismatch")
    raw5 = source.encode(teacher)
    q5 = source.decode(raw5, teacher.shape)
    visits = [(i, v) for i, (p, v) in enumerate(layout["visits"]) if p == physical]
    training = [np.concatenate([x[:, i] for x in splits["train"].values()]) for i, _ in visits]
    order = rank_blocks(training, up, native_up, teacher, q6, q5)
    candidates = {"q6": q6}
    frozen = {}
    for n5 in BUDGETS:
        name = label(n5)
        data = pack(raw6, raw5, order, n5)
        decoded = decode(data, n5, source)
        if not np.array_equal(decoded, mix(q6, q5, order, n5)):
            raise ValueError("packed mixed projection disagrees with assignment")
        candidates[name] = decoded
        raw = envelope(layout["base"], physical, n5, data)
        frozen[name] = dict(n5=n5, size=len(data), digest=raw[48:80].hex())
        with (args.output / f"{physical}.{name}").open("xb") as f:
            f.write(raw)
        del raw, data

    # An equal-size random assignment distinguishes ranking from the bit budget.
    rng = np.random.default_rng(4600+physical)
    random_order = rng.random(order.shape).argsort(axis=1)
    candidates["random24"] = mix(q6, q5, random_order, 24)
    cases, expected = {}, {}
    for split in ("select", "audit", "test"):
        expected[split] = [(name, v) for name in splits[split] for _, v in visits]
        for name, xs in splits[split].items():
            for i, v in visits:
                cases[name, v] = xs[:, i]
    scores = evaluate_down(cases, up, native_up, teacher, candidates)
    keys = {k: expected[k] for k in ("select", "audit")}
    chosen = choose({k: scores[k] for group in keys.values() for k in group}, keys)
    return dict(physical=physical, visits=[v for _, v in visits], q6_bytes=len(raw6),
                q5_sha256=sha256(raw5).hexdigest(), candidates=frozen,
                selected=chosen > 0, selected_n5=chosen,
                scores=[dict(split=split, prompt=name, visit=v, **scores[name, v])
                        for split, group in expected.items() for name, v in group])


def run(args):
    from lut8_q4_source import Q5Source
    source = Q5Source(args.library)

    def fit(p, layout, splits, weights):
        return trial(p, layout, splits, weights, source, args)

    run_trials(args, fit, budgets=BUDGETS)


if __name__ == "__main__":
    run(trial_parser(__doc__).parse_args())
