"""Choose standard Q4_K GDP V rows using complete Metal block replays.

Splice only whole recurrent channel groups. Each choice covers all three
delta steps and every logical visit of one physical tensor. The objective
retains cross terms between groups after the output projection and the
loop-dependent residual gate.
"""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from gdp_block_solver import (
    BlockObjective, GROUPS, GROUP_ROWS, Q4K_MATRIX_BYTES, WIDTH, splice_q4k_rows,
)
from gdp_v_pack import checked, check_headers, digest, layout, overlay, require, write_json
from lut8_down import decode

GROUP_WIDTH = GROUP_ROWS


def load(path):
    raw = path.read_bytes()
    return json.loads(raw), digest(raw)


def index_inputs(data, train, evaluate):
    require((data["version"], data["width"], data["dtype"], data["endianness"], data["order"])
            == (1, WIDTH, "float32", "little", "row-major"), "invalid block input format")
    require(train and evaluate and len(set(train + evaluate)) == len(train + evaluate),
            "overlapping or empty splits")
    names, sequences, visits = {}, set(), None
    for record in data["prompts"]:
        name = record["input"]
        ids = tuple(record["ids"])
        require(name and name == Path(name).name and name not in names
                and 1 <= len(ids) <= 256 and len(ids) == record["rows"] and ids not in sequences
                and all(type(i) is int and 0 <= i < 131072 for i in ids), "invalid or duplicate prompt")
        sequences.add(ids)
        names[name] = len(ids)
        pairs = [(v["physical"], v["logical"]) for v in record["visits"]]
        if visits is None:
            visits = pairs
        require(pairs == visits, "inconsistent input visits")
    require(set(train + evaluate) == set(names), "missing or unused block prompts")
    by_layer = defaultdict(list)
    for i, j in visits:
        by_layer[i].append(j)
    matrices = [dict(layer=i, visits=js) for i, js in sorted(by_layer.items())]
    require(layout(matrices) == visits and len(matrices) == 13 and len(visits) == 17,
            "not the complete two-pass GDP V layout")
    return names, matrices


class Replay:
    def __init__(self, directory, inputs_sha, model_sha, names, matrices, weights=None):
        self.root = directory
        data, self.sha = load(directory / "gdp_block_replay.json")
        self.weights = weights
        self.payloads = {}
        self.overlay_sha = None
        pairs = layout(matrices)
        if weights is not None:
            source, self.overlay_sha = load(weights / "manifest.json")
            self.payloads = {t["physical_id"]: t["payload"]["sha256"] for t in source["tensors"]}
            sources = {t["physical_id"]: t["source"]["sha256"] for t in source["tensors"]}
            for m in matrices:
                i = m["layer"]
                require(i in sources and m.setdefault("q6", sources[i]) == sources[i],
                        "inconsistent V source")
            require(overlay(matrices, self.payloads) == source, "candidate layout mismatch")
        require((data["version"], data["inputs_sha256"], data["model_sha256"], data["overlay_sha256"])
                == (1, inputs_sha, model_sha, self.overlay_sha), "replay provenance mismatch")
        self.projections = {p["physical"]: (p["type"], p["sha256"]) for p in data["projections"]}
        require(set(self.projections) == {m["layer"] for m in matrices}
                and len(self.projections) == len(data["projections"]), "projection mismatch")
        self.visits = {}
        self.names = names
        for entry in data["prompts"]:
            name = entry["input"]
            require(name in names and name not in self.visits and names[name] == entry["rows"],
                    "prompt or length mismatch")
            require([(v["physical"], v["logical"]) for v in entry["visits"]] == pairs,
                    "missing or reordered replay visit")
            self.visits[name] = {v["logical"]: v for v in entry["visits"]}
        require(set(names) == set(self.visits), "incomplete replay")

    def weight(self, i):
        return checked(self.weights / f"{i}.q4", Q4K_MATRIX_BYTES, self.payloads[i])

    def projection(self, i):
        kind, sha = self.projections[i]
        require(kind in ("Q4_K", "Q6_K"), "expected quantized ssm_out")
        size = WIDTH * (WIDTH // 256) * (144 if kind == "Q4_K" else 210)
        w = decode(checked(self.root / f"{i}.out", size, sha), kind, (WIDTH, WIDTH))
        require(np.isfinite(w).all(), "nonfinite ssm_out")
        return w

    def tensor(self, name, j, key):
        visit = self.visits[name][j]
        i = visit["physical"]
        shape = (WIDTH,) if key == "gate" else (self.names[name], WIDTH)
        path = self.root / f"{name}.blk{i}.visit{j}.{key}.f32"
        raw = checked(path, int(np.prod(shape)) * 4, visit[key])
        x = np.frombuffer(raw, "<f4").reshape(shape)
        require(np.isfinite(x).all(), "nonfinite replay tensor")
        return x


def check_teacher(inputs, teacher):
    """Anchor the isolated replay in the BF16 graph, before any group fitting."""
    for prompt in inputs["prompts"]:
        name = prompt["input"]
        for visit in prompt["visits"]:
            j = visit["logical"]
            require(teacher.visits[name][j]["output"] == visit["delta_sha256"],
                    f"isolated BF16 output differs from the full graph at {name}, visit {j}")


def contributions(y0, alternatives, w, gate):
    """Return additive output changes for each complete RMS group and policy."""
    n, width = y0.shape
    require(width == WIDTH and gate.shape == (WIDTH,) and w.shape == (WIDTH, WIDTH)
            and all(y.shape == y0.shape for y in alternatives), "wrong replay shape")
    result = np.empty((GROUPS, len(alternatives), n, WIDTH), dtype=np.float32)
    for g in range(GROUPS):
        cols = slice(g * GROUP_WIDTH, (g + 1) * GROUP_WIDTH)
        stacked = np.concatenate([y[:, cols] - y0[:, cols] for y in alternatives])
        result[g] = (stacked @ w[:, cols].T).reshape(len(alternatives), n, WIDTH)
    result *= gate
    return result


def combine(base, changes, chosen):
    out = base.copy()
    for g, k in enumerate(chosen):
        if k:
            out += changes[g, k - 1]
    return out


def relative_sse(reference, output):
    def energy(x):
        return float(np.einsum("ij,ij->", x, x, dtype=np.float64))
    den = energy(reference)
    require(den > 0 and np.isfinite(den), "zero or nonfinite reference")
    return energy(output - reference) / den


def check_composition(predicted, actual):
    # A mixed Metal dot product and a sum of FP32 deltas may round differently.
    error = relative_sse(actual, predicted) ** 0.5
    require(error <= 0.00002, f"block reconstruction error {error} exceeds bound")
    return error


def evaluate_visit(bank, teacher, q6, layer, logical, name, w):
    target = teacher.tensor(name, logical, "output")
    gate = bank[0].tensor(name, logical, "gate")
    for other in bank[1:] + [q6]:
        require(np.array_equal(gate, other.tensor(name, logical, "gate")),
                "candidate gate differs within a visit")
    y = [r.tensor(name, logical, "y") for r in bank]
    outputs = [r.tensor(name, logical, "output") for r in bank]
    changes = contributions(y[0], y[1:], w, gate)
    errors = [check_composition(outputs[0] + changes[:, k].sum(axis=0), out)
              for k, out in enumerate(outputs[1:])]
    return outputs[0], changes, target, dict(
        prompt=name, physical=layer, logical=logical,
        q6=relative_sse(target, q6.tensor(name, logical, "output")),
        candidates=[relative_sse(target, out) for out in outputs],
        reconstruction=max(errors))


def verify_choice(bank, result, name, j, chosen, prediction, target, record):
    measured = result.tensor(name, j, "output")
    record["actual"] = relative_sse(target, measured)
    record["replay_error"] = check_composition(prediction, measured)
    # Each complete recurrent group must survive the splice bit for bit.
    mixed = result.tensor(name, j, "y").view("<u4")
    for k in set(chosen):
        source = bank[k].tensor(name, j, "y").view("<u4")
        for g, policy in enumerate(chosen):
            if k == policy:
                cols = slice(g * GROUP_WIDTH, (g + 1) * GROUP_WIDTH)
                require(np.array_equal(mixed[:, cols], source[:, cols]),
                        f"RMS group {g} changed at {name}, visit {j}")


def check_training(scores, chosen, penalty):
    """Compare measured losses, even for improvements below the reconstruction bound."""
    def mean(values):
        return math.fsum(values) / len(scores)

    actual = mean(r["actual"] for r in scores)
    uniform = [mean(r["candidates"][k] for r in scores)
               for k in range(len(scores[0]["candidates"]))]
    best = min(v + (GROUPS * penalty if k else 0) for k, v in enumerate(uniform))
    require(actual + penalty * sum(k != 0 for k in chosen) <= best + 1e-12,
            "measured training loss exceeds a uniform candidate")
    return actual


def run(args):
    data, inputs_sha = load(args.inputs / "gdp_block_inputs.json")
    names, matrices = index_inputs(data, args.train, args.evaluate)
    teacher = Replay(args.teacher, inputs_sha, data["model_sha256"], names, matrices)
    check_teacher(data, teacher)

    def quant(directory, weights=None):
        return Replay(directory, inputs_sha, data["mapping_model_sha256"], names, matrices, weights)

    q6 = quant(args.q6)
    bank = [quant(directory, weights) for directory, weights in args.candidate]
    require(2 <= len(bank) <= 5 and len({r.overlay_sha for r in bank}) == len(bank),
            "expected two to five distinct candidates")
    require(all(r.projections == q6.projections for r in bank), "inconsistent output weights")
    out = args.output
    out.mkdir(mode=0o700)
    if args.replay:
        fitted, replay = args.replay
        result = quant(replay, fitted)
        require(result.projections == q6.projections, "inconsistent fitted projection")
    else:
        result = None
        (out / "fit").mkdir()

    reports, hashes = [], {}
    for matrix in matrices:
        i = matrix["layer"]
        w = q6.projection(i)
        weights = [r.weight(i) for r in bank]
        for alternative in weights[1:]:
            check_headers(weights[0], alternative)
        objective = BlockObjective(len(bank))
        scores = []
        for name in args.train:
            for j in matrix["visits"]:
                base, changes, target, record = evaluate_visit(bank, teacher, q6, i, j, name, w)
                objective.add(base, changes, target)
                if not result:
                    scores.append(record)
        chosen, _ = objective.solve(penalty=args.penalty)
        best = objective.score(chosen)
        require(best <= objective.score([0] * GROUPS) + 1e-10, "worse training objective")
        packed = splice_q4k_rows(weights[0], weights[1:], chosen)
        check_headers(weights[0], packed)
        hashes[i] = digest(packed)
        if result:
            require(result.weight(i) == packed, "fitted bytes differ from recomputed optimum")
        else:
            (out / "fit" / f"{i}.q4").write_bytes(packed)
        # Re-run train rows only after the choice is frozen. The exhaustive
        # search is exact for the quadratic proxy, not for Metal rounding.
        prompts = args.train + args.evaluate if result else args.evaluate
        for name in prompts:
            for j in matrix["visits"]:
                base, changes, target, record = evaluate_visit(bank, teacher, q6, i, j, name, w)
                prediction = combine(base, changes, chosen)
                record["predicted"] = relative_sse(target, prediction)
                if result:
                    verify_choice(bank, result, name, j, chosen, prediction, target, record)
                scores.append(record)
        measured = None
        if result:
            training = [r for r in scores if r["prompt"] in args.train]
            measured = check_training(training, chosen, args.penalty)
        reports.append(dict(layer=i, chosen=chosen, train_sse=best, measured_train_sse=measured,
                            scores=scores))
        print(f"layer={i} visits={matrix['visits']} chosen={chosen} train_sse={best:.9g}", flush=True)
    if not result:
        write_json(out / "fit/manifest.json", overlay(matrices, hashes))
    write_json(out / "scores.json", dict(version=1, train=args.train, evaluation=args.evaluate,
               penalty=args.penalty, inputs=inputs_sha, teacher=teacher.sha, q6=q6.sha,
               candidates=[r.sha for r in bank], verified=result.sha if result else None,
               layers=reports))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("inputs", "teacher", "q6", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--candidate", type=Path, nargs=2, action="append", required=True,
                        metavar=("REPLAY", "V_DIR"))
    parser.add_argument("--replay", type=Path, nargs=2, metavar=("FITTED_V_DIR", "FITTED_REPLAY"))
    parser.add_argument("--penalty", type=float, default=0.0)
    for key in ("train", "evaluate"):
        parser.add_argument("--" + key, nargs="+", required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
