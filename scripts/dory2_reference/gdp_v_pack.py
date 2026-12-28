"""Fit activation-aware GDP V overlays while keeping the GGML Q4_K ABI.

Only the named training prompts enter the optimizer. Score the frozen
weights separately on every supplied evaluation prompt and logical visit.
The optional subset command changes the selection without fitting again.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from lut8_down import decode
from lut8_q4_source import Q4Source

SHAPE = (9216, 3072)
WIDTH = SHAPE[1]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def checked(path, size, expected):
    require(path.stat().st_size == size, f"wrong size for {path}")
    data = path.read_bytes()
    require(len(data) == size and digest(data) == expected, f"wrong content for {path}")
    return data


def layout(matrices):
    pairs = [(m["layer"], visit) for m in matrices for visit in m["visits"]]
    require(matrices and len({m["layer"] for m in matrices}) == len(matrices)
            and all(len(m["visits"]) in (1, 2) for m in matrices)
            and all(type(k) is int and k >= 0 for pair in pairs for k in pair)
            and len({v for _, v in pairs}) == len(pairs), "invalid V layout")
    return sorted(pairs, key=lambda pair: pair[1])


def inputs(data, model, matrices, train, evaluate):
    require((data["version"], data["model_sha256"], data["width"], data["dtype"],
             data["endianness"], data["order"]) ==
            (1, model, WIDTH, "float32", "little", "row-major"), "wrong input source")
    rows = data["rows"]
    require(type(rows) is int and 1 <= rows <= 1024, "invalid capture size")
    require(train and evaluate and len(set(train + evaluate)) == len(train + evaluate),
            "overlapping or empty splits")
    expected = layout(matrices)
    indexed, sequences = {}, set()
    for prompt in data["prompts"]:
        name = prompt["input"]
        ids = tuple(prompt["ids"])
        require(name and name == Path(name).name and name not in indexed and ids not in sequences
                and len(ids) >= rows and all(type(i) is int and 0 <= i < 131072 for i in ids),
                "invalid or duplicate prompt")
        sequences.add(ids)
        visits = prompt["visits"]
        require([(v["physical"], v["logical"]) for v in visits] == expected,
                "missing, reordered or duplicate visit")
        indexed[name] = {v["logical"]: v for v in visits}
    require(set(indexed) == set(train + evaluate), "unassigned or missing prompt")
    return {key: indexed[key] for key in train + evaluate}


def batches(root, records, matrix, rows):
    result = {}
    for name, by_visit in records.items():
        for visit in matrix["visits"]:
            item = by_visit[visit]
            path = f"{name}.blk{matrix['layer']}.visit{visit}.f32"
            require(item["file"] == path, "wrong capture path")
            raw = checked(root / path, rows * WIDTH * 4, item["sha256"])
            x = np.frombuffer(raw, dtype="<f4").reshape(rows, WIDTH)
            require(np.isfinite(x).all(), "nonfinite GDP input")
            result[name, visit] = x
    return result


def training(batch, train):
    return np.concatenate([x for (name, _), x in batch.items() if name in train])


def check_headers(plain, fitted):
    require(len(plain) == len(fitted) and len(plain) > 0 and len(plain) % 144 == 0,
            "invalid Q4_K extent")
    a, b = (np.frombuffer(raw, np.uint8).reshape(-1, 144) for raw in (plain, fitted))
    require(np.array_equal(a[:, :16], b[:, :16]), "Q4_K header changed")


def overlay(matrices, hashes):
    visits = layout(matrices)
    require(set(hashes) == {m["layer"] for m in matrices}, "missing payload")
    tensors = []
    for m in matrices:
        i = m["layer"]
        tensors.append(dict(physical_id=i, name=f"blk.{i}.attn_v.weight",
                            shape=[WIDTH, SHAPE[0]], visit_count=len(m["visits"]),
                            source=dict(type="Q6_K", nbytes=9216 * 2520, sha256=m["q6"]),
                            payload=dict(file=f"{i}.q4", type="Q4_K", nbytes=9216 * 1728,
                                         sha256=hashes[i])))
    return dict(schema="dory2-gdp-v-q4k-ac", version=1, loops=2, cache_mode="per_loop",
                visits=[list(pair) for pair in visits], tensors=tensors)


def write_json(path, obj):
    with path.open("x") as f:
        json.dump(obj, f, indent=2, allow_nan=False)
        f.write("\n")


def subset(source, out, layers):
    original = json.loads((source / "manifest.json").read_text())
    require(layers and len(layers) == len(set(layers)), "duplicate layer")
    matrices, hashes = [], {}
    for t in original["tensors"]:
        i = t["physical_id"]
        matrices.append(dict(layer=i, visits=[v for k, v in original["visits"] if k == i],
                             q6=t["source"]["sha256"]))
        hashes[i] = t["payload"]["sha256"]
    require(original == overlay(matrices, hashes), "invalid source overlay")
    require(set(layers) <= hashes.keys(), "unknown layer")
    out.mkdir(mode=0o700)
    for i in layers:
        filename = f"{i}.q4"
        (out / filename).write_bytes(checked(source / filename, 9216 * 1728, hashes[i]))
    write_json(out / "manifest.json", overlay([m for m in matrices if m["layer"] in layers],
                                              {i: hashes[i] for i in layers}))


def score(batch, teacher, candidates, train):
    # Keep per-visit and per-prompt errors. An average can hide a failed second pass.
    x = np.concatenate(list(batch.values()))
    rows = next(iter(batch.values())).shape[0]
    target = x @ teacher.T
    def norm(y):
        z = y.reshape(len(batch), rows * SHAPE[0])
        return np.sqrt(np.einsum("ij,ij->i", z, z, dtype=np.float64))
    denom = norm(target)
    require(np.all(denom > 0), "zero teacher output")
    errors = {kind: norm(x @ weights.T - target) / denom for kind, weights in candidates.items()}
    return [dict(prompt=name, logical=visit, split="train" if name in train else "evaluation",
                 relative_l2={k: float(values[i]) for k, values in errors.items()})
            for i, (name, visit) in enumerate(batch)]


def fit(args):
    matrices = json.loads((args.matrices / "matrices.json").read_text())
    data = json.loads((args.inputs / "gdp_v_inputs.json").read_text())
    require(matrices["version"] == 1 and data["mapping_model_sha256"] == matrices["base"],
            "wrong mapping model")
    records = inputs(data, matrices["model"], matrices["matrices"], args.train, args.evaluate)
    source = Q4Source(args.library)
    out = args.output
    out.mkdir(mode=0o700)
    hashes = {"plain": {}, "fit": {}}
    for kind in hashes:
        (out / kind).mkdir()
    results = []
    for m in matrices["matrices"]:
        i = m["layer"]
        x = batches(args.inputs, records, m, data["rows"])
        raw = checked(args.matrices / f"{i}.bf16", 9216 * WIDTH * 2, m["bf16"])
        w = (np.frombuffer(raw, "<u2").astype(np.uint32) << 16).view(np.float32).reshape(SHAPE)
        q6 = checked(args.matrices / f"{i}.q6", 9216 * 2520, m["q6"])
        plain = source.encode(w)
        path = out / "plain" / f"{i}.q4"
        path.write_bytes(plain)
        fitted = out / "fit" / path.name
        with tempfile.TemporaryDirectory(dir=out) as tmp:
            train = Path(tmp) / "train.f32"
            training(x, args.train).tofile(train)
            bf16 = Path(tmp) / "teacher.bf16"
            bf16.write_bytes(raw)
            command = [args.fitter, "--bf16", bf16, "--naive-q4", path, "--activations", train,
                       "--output-q4", fitted, "--rows", str(SHAPE[0]), "--threads", str(args.threads),
                       "--passes", str(args.passes), "--anchor", args.anchor]
            if args.ridge is not None:
                command.extend(["--ridge", str(args.ridge)])
            subprocess.run(command, check=True)
        packed = fitted.read_bytes()
        check_headers(plain, packed)
        hashes["plain"][i], hashes["fit"][i] = digest(plain), digest(packed)
        candidates = {"q6": decode(q6, "Q6_K", SHAPE), "plain": decode(plain, "Q4_K", SHAPE),
                      "fit": decode(packed, "Q4_K", SHAPE)}
        scores = score(x, w, candidates, args.train)
        item = dict(layer=i, scores=scores)
        results.append(item)
        print(json.dumps(item, allow_nan=False), flush=True)
    write_json(out / "scores.json", dict(train=args.train, evaluation=args.evaluate,
               model=matrices["model"], base=matrices["base"], rows=data["rows"],
               passes=args.passes, ridge=args.ridge, anchor=args.anchor, scores=results))
    for kind, entries in hashes.items():
        write_json(out / kind / "manifest.json", overlay(matrices["matrices"], entries))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    build = sub.add_parser("fit")
    for arg in ("matrices", "inputs", "library", "fitter", "output"):
        build.add_argument("--" + arg, type=Path, required=True)
    for arg in ("train", "evaluate"):
        build.add_argument("--" + arg, nargs="+", required=True)
    build.add_argument("--threads", type=int, default=4)
    build.add_argument("--passes", type=int, default=1)
    build.add_argument("--ridge", type=float, default=12.0)
    build.add_argument("--anchor", choices=("plain", "bf16"), default="bf16")
    select = sub.add_parser("subset")
    select.add_argument("source", type=Path)
    select.add_argument("output", type=Path)
    select.add_argument("layers", type=int, nargs="+")
    args = parser.parse_args()
    if args.action == "subset":
        subset(args.source, args.output, args.layers)
    else:
        fit(args)


if __name__ == "__main__":
    main()
