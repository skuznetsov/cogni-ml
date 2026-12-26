"""Measure Q4_K plus a shared residual dictionary in place of Q6_K FFN down.

This is an offline experiment. Its diagnostic payloads are never loaded
by the production GGUF reader. One physical matrix serves both visits.
"""
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import subprocess

import numpy as np

import lut8_down
from lut8_pack import load_splits, read_matrix
from lut8_pair import projection_layout
from lut8_select import gate_scores


def _hidden(x, up):
    y = np.empty((len(x), len(up)), dtype="f8")
    for start in range(0, len(up), 256):
        sl = slice(start, start+256)
        y[:, sl] = x @ up[sl].astype("f8").T
    np.maximum(y, 0, out=y)
    np.square(y, out=y)
    if not np.isfinite(y).all():
        raise ValueError("nonfinite FFN hidden state")
    return y


def training_energy(inputs, up, *, half_damped=False):
    x = np.concatenate(inputs).astype("f8")
    hidden = _hidden(x, up)
    energy = np.mean(hidden*hidden, axis=0)
    if not np.isfinite(energy).all() or not np.any(energy > 0):
        raise ValueError("invalid training energy")
    if half_damped:
        return 0.5*energy + 0.5*energy.mean()
    return energy


def evaluate(cases, up, native_up, teacher, q6, q4, hybrid):
    return evaluate_down(cases, up, native_up, teacher, dict(q6=q6, q4=q4, hybrid=hybrid))


def evaluate_down(cases, up, native_up, teacher, candidates):
    """Accumulate the full pre-residual FFN error at matching BF16 inputs."""
    if not cases or not candidates or any(w.shape != teacher.shape for w in candidates.values()):
        raise ValueError("missing cases or inconsistent down shapes")
    x = np.concatenate(list(cases.values())).astype("f8")
    ref_hidden, hidden = _hidden(x, up), _hidden(x, native_up)
    sums = np.zeros((len(x), 1 + len(candidates)), dtype="f8")
    for start in range(0, len(teacher), 256):
        sl = slice(start, start+256)
        ref = ref_hidden @ teacher[sl].astype("f8").T
        sums[:, 0] += np.sum(ref*ref, axis=1)
        for i, w in enumerate(candidates.values(), 1):
            err = hidden @ w[sl].astype("f8").T - ref
            sums[:, i] += np.sum(err*err, axis=1)
    if not np.isfinite(sums).all():
        raise ValueError("nonfinite projection")
    result, start = {}, 0
    for key, rows in cases.items():
        ref, *errors = sums[start:start+len(rows)].sum(axis=0)
        if ref <= 0:
            raise ValueError("zero BF16 reference norm")
        result[key] = dict(zip(candidates, map(float, np.sqrt(errors/ref))))
        start += len(rows)
    return result


def select(scores, expected):
    """A replacement must beat Q6_K and justify its extra bytes over plain Q4_K."""
    if set(expected) != {"select", "audit"} or set(scores) != set(expected["select"]+expected["audit"]):
        return False
    for keys in expected.values():
        for control in ("q6", "q4"):
            values = {k: dict(base_relative_l2=scores[k][control],
                              lut_relative_l2=scores[k]["hybrid"]) for k in keys}
            if not gate_scores(values, keys)["accepted"]:
                return False
    return True


def trial(physical, layout, splits, weights, source, output, half_damped):
    import lut8_res4
    up, native_up, teacher, q6 = weights
    columns = [(i, v) for i, (p, v) in enumerate(layout["visits"]) if p == physical]
    inputs = [x[:, i] for x in splits["train"].values() for i, _ in columns]
    energy = training_energy(inputs, native_up, half_damped=half_damped)
    raw = source.encode(teacher)
    q4 = lut8_down.decode(raw, "Q4_K", teacher.shape)
    if not np.array_equal(q4, source.decode(raw, teacher.shape)):
        raise ValueError("Q4_K decode disagrees with GGML")
    seed = 4500 + physical
    blob = lut8_res4.fit(raw, teacher, energy, seed)
    hybrid = lut8_res4.decode(raw, blob, teacher.shape)
    # Freeze the actual packed bytes before evaluating any held-out case.
    key = bytes.fromhex(layout["base"]) + physical.to_bytes(4, "little")
    digest = sha256(key + raw + blob).digest()
    with (output / f"{physical}.q4r").open("xb") as f:
        f.write(b"DORYQ4R1" + key + digest + raw + blob)
    cases = {}
    expected = {}
    for split in ("select", "audit", "test"):
        expected[split] = [(name, v) for name in splits[split] for _, v in columns]
        for name, xs in splits[split].items():
            for i, v in columns:
                cases[name, v] = xs[:, i]
    scores = evaluate(cases, up, native_up, teacher, q6, q4, hybrid)
    keys = {k: expected[k] for k in ("select", "audit")}
    selected = select({key: scores[key] for group in keys.values() for key in group}, keys)
    return dict(physical=physical, visits=[v for _, v in columns], seed=seed,
                digest=digest.hex(), q4_sha256=sha256(raw).hexdigest(),
                q6_bytes=q6.size//256*210, q4_bytes=len(raw), extra_bytes=len(blob),
                selected=selected,
                scores=[dict(split=split, prompt=name, visit=v, **scores[name, v])
                        for split, group in expected.items() for name, v in group])


def run(args):
    from lut8_q4_source import Q4Source
    source = Q4Source(args.library)

    def fit(p, layout, splits, weights):
        return trial(p, layout, splits, weights, source, args.output, args.half_damped)

    run_trials(args, fit, half_damped=args.half_damped)


def run_trials(args, fit, *, projection="down", **metadata):
    """Stream physical FFNs while bounding in-flight work and checking split overlap."""
    args.output.mkdir(mode=0o700)
    command = [args.reader, args.bf16, args.base, f"--{projection}-layout"]
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        try:
            layout = json.loads(proc.stdout.readline())
            descriptors = projection_layout(layout, args.base.stat().st_size, projection)
            ids = [p for p, d in descriptors.items() if projection == "up" or d["kind"] == "Q6_K"]
            n_layers, n_visits = (23, 33) if projection == "up" else (17, 26)
            visits = layout["visits"]
            if (len(ids) != n_layers or len(visits) != 33 or len(set(v for _, v in visits)) != 33
                    or sum(p in ids for p, _ in visits) != n_visits):
                raise ValueError("expected the two-pass Dory2 4B Q4_K_M layout")
            paths = {k: getattr(args, k) for k in ("train", "select", "audit", "test")}
            # Validate all four partitions for overlap in a single pass.
            splits = load_splits(layout, dict(paths, audit=args.audit+args.test))
            splits["test"] = {f.name: splits["audit"].pop(f.name) for f in args.test}
            records, pending = [], deque()

            def collect():
                row = pending.popleft().result()
                print(f'layer={row["physical"]} selected={row["selected"]} '
                      f'visits={row["visits"]}', flush=True)
                records.append(row)
                with (args.output / "progress.jsonl").open("a") as f:
                    print(json.dumps(row, allow_nan=False), file=f)

            with ThreadPoolExecutor(max_workers=args.jobs) as pool:
                for p in ids:
                    if len(pending) >= args.jobs:
                        collect()
                    proc.stdin.write(f"{p}\n".encode())
                    proc.stdin.flush()
                    weights = [read_matrix(proc.stdout, shape) for shape in
                               [(12288, 3072)]*2 + [(3072, 12288)]*2]
                    pending.append(pool.submit(fit, p, layout, splits, weights))
                    del weights
                proc.stdin.close()
                while pending:
                    collect()
            if proc.wait() != 0:
                raise RuntimeError("matrix reader failed")
        except BaseException:
            proc.kill()
            raise
    report = dict(layout=layout, **metadata, layers=records,
                  splits={k: list(v) for k, v in splits.items()},
                  selected=[r["physical"] for r in records if r["selected"]])
    (args.output / "selection.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    print(f'selected={report["selected"]}', flush=True)


def trial_parser(description, *, library=True):
    parser = argparse.ArgumentParser(description=description)
    if library:
        parser.add_argument("--library", required=True, type=Path)
    for key in ("reader", "bf16", "base", "output"):
        parser.add_argument("--"+key, required=True, type=Path)
    for key in ("train", "select", "audit", "test"):
        parser.add_argument("--"+key, nargs="+", required=True, type=Path)
    parser.add_argument("--jobs", type=int, choices=range(1, 5), default=1)
    return parser


if __name__ == "__main__":
    parser = trial_parser(__doc__)
    parser.add_argument("--half-damped", action="store_true",
                        help="mix activation energy equally with its across-channel mean")
    run(parser.parse_args())
