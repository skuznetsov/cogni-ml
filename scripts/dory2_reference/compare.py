#!/usr/bin/env python3
"""Compare two Dory trace directories using their manifest shapes and f32 files."""
import argparse
import array
import heapq
import json
import math
from pathlib import Path
import sys


def load_manifest(root):
    entries = {}
    for line in (root / "manifest.jsonl").read_text().splitlines():
        entry = json.loads(line)
        name, file = entry["name"], entry["file"]
        if name in entries or Path(file).name != file or entry["dtype"] != "f32le":
            raise ValueError(f"Invalid manifest entry: {name}")
        if len(entry["shape"]) != 4 or any(not isinstance(n, int) or n < 1 for n in entry["shape"]):
            raise ValueError(f"Invalid shape: {name}")
        entries[name] = entry
    return entries


def check_scope(reference, candidate):
    a = json.loads((reference / "run.json").read_text())
    b = json.loads((candidate / "run.json").read_text())
    for key in ("loops", "kv_mode", "kv_dtype", "context", "batch", "flash", "ids"):
        if key not in a or key not in b or a[key] != b[key]:
            raise ValueError(f"Trace scope mismatch: {key}")
    if a.get("start_position", 0) != b.get("start_position", 0):
        raise ValueError("Trace scope mismatch: start_position")
    if "model_file" in a and "model_file" in b and a["model_file"] != b["model_file"]:
        raise ValueError("Trace scope mismatch: model_file")


def read_values(root, entry):
    values = array.array("f")
    if values.itemsize != 4:
        raise ValueError("This platform does not have 32-bit floats")
    values.frombytes((root / entry["file"]).read_bytes())
    if sys.byteorder != "little":
        values.byteswap()
    if len(values) != math.prod(entry["shape"]):
        raise ValueError(f"Wrong file size: {entry['name']}")
    return values


def compare_values(a, b):
    max_abs = 0.0
    delta_squared = 0.0
    reference_squared = 0.0
    for i, (x, y) in enumerate(zip(a, b)):
        if not math.isfinite(x) or not math.isfinite(y):
            raise ValueError(f"Non-finite value at index {i}")
        diff = abs(x-y)
        max_abs = max(max_abs, diff)
        delta_squared += diff*diff
        reference_squared += x*x
    rel = math.sqrt(delta_squared/reference_squared) if reference_squared else (0.0 if not delta_squared else None)
    return {"max_abs": max_abs, "relative_l2": rel}


def compare_logits(a, b, vocab, k):
    rows = []
    for offset in range(0, len(a), vocab):
        ar = a[offset:offset+vocab]
        br = b[offset:offset+vocab]
        top_a = heapq.nlargest(max(2, k), range(vocab), key=lambda i: (ar[i], -i))
        top_b = heapq.nlargest(max(2, k), range(vocab), key=lambda i: (br[i], -i))
        rows.append({
            "token_index": offset//vocab,
            "reference_top_k": top_a[:k],
            "candidate_top_k": top_b[:k],
            "reference_margin": ar[top_a[0]] - ar[top_a[1]],
            "candidate_margin": br[top_b[0]] - br[top_b[1]],
            "greedy_equal": top_a[0] == top_b[0],
        })
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--tensor", action="append", help="Compare only these named tensors")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--max-abs", type=float, help="Optional absolute error ceiling")
    parser.add_argument("--relative-l2", type=float, help="Optional relative L2 ceiling")
    args = parser.parse_args()
    if args.top_k < 1 or any(x is not None and (not math.isfinite(x) or x < 0)
                             for x in (args.max_abs, args.relative_l2)):
        parser.error("Thresholds and top-k must be nonnegative, with top-k at least 1")
    try:
        check_scope(args.reference, args.candidate)
        ref = load_manifest(args.reference)
        candidate = load_manifest(args.candidate)
        names = args.tensor or sorted(set(ref) | set(candidate))
        failed = False
        for name in names:
            if name not in ref or name not in candidate:
                raise ValueError(f"Missing tensor: {name}")
            if ref[name]["shape"] != candidate[name]["shape"]:
                raise ValueError(f"Shape mismatch: {name}")
            a = read_values(args.reference, ref[name])
            b = read_values(args.candidate, candidate[name])
            metrics = compare_values(a, b)
            row = {"name": name, "shape": ref[name]["shape"], **metrics}
            if name == "logits":
                if ref[name]["shape"][0] < 2 or args.top_k > ref[name]["shape"][0]:
                    raise ValueError("Logits require at least two vocabulary entries and top-k within the vocabulary")
                row["rows"] = compare_logits(a, b, ref[name]["shape"][0], args.top_k)
                row["first_greedy_mismatch"] = next((r["token_index"] for r in row["rows"] if not r["greedy_equal"]), None)
            if args.max_abs is not None and metrics["max_abs"] > args.max_abs:
                failed = True
            if args.relative_l2 is not None and (metrics["relative_l2"] is None or metrics["relative_l2"] > args.relative_l2):
                failed = True
            print(json.dumps(row, allow_nan=False))
        return 1 if failed else 0
    except (OSError, KeyError, ValueError, json.JSONDecodeError) as exc:
        print(f"compare: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
