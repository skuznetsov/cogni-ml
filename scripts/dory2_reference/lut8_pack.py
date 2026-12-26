"""Fit LUT8 up and optional native down codes across both Dory2 visits."""
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import tempfile
import time

import numpy as np

from lut8_fit import build_helper, fit
from lut8_select import decision, score_cases


def load_splits(layout, splits):
    """Require disjoint prompts, including reused prefixes and captured spans."""
    names = set()
    sequences = []
    result = {}
    for split in ("train", "select", "audit"):
        result[split] = {}
        for path in splits[split]:
            with path.open("rb") as f:
                h = json.loads(f.readline())
                ids, rows = h["ids"], h["rows"]
                if (h["version"] != 1 or h["model"] != layout["model"]
                        or h["visits"] != layout["visits"] or path.name in names
                        or type(rows) is not int or not isinstance(ids, list)
                        or not 1 <= rows <= min(len(ids), 1024)
                        or any(type(i) is not int or not 0 <= i < 131072 for i in ids)):
                    raise ValueError(f"invalid capture metadata or duplicate name: {path}")
                for other, n in sequences:
                    width = min(rows, n, 32)
                    spans = {tuple(other[i:i+width]) for i in range(len(other)-width+1)}
                    if (ids[:len(other)] == other or other[:len(ids)] == ids
                            or any(tuple(ids[i:i+width]) in spans for i in range(len(ids)-width+1))):
                        raise ValueError(f"overlapping prompts: {path}")
                sequences.append((ids, rows))
                names.add(path.name)
                values = np.frombuffer(f.read(), dtype="<f4").reshape(rows, len(h["visits"]), 3072)
                if not np.isfinite(values).all():
                    raise ValueError(f"nonfinite capture: {path}")
                result[split][path.name] = values
        if not result[split]:
            raise ValueError(f"empty split: {split}")
    return result


def read_matrix(stream, shape):
    a = np.empty(shape, dtype="<f4")
    if stream.readinto(memoryview(a).cast("B")) != a.nbytes:
        raise EOFError("short matrix read")
    return a


def optimize(physical, visits, splits, weights, library, down_source=None, pool=False):
    up, base, down, downq = weights
    columns = [(i, logical) for i, (p, logical) in enumerate(visits) if physical == p]
    train = np.stack([np.concatenate([x[:, i] for x in splits["train"].values()])
                      for i, _ in columns])
    energy = np.mean(np.square(train, dtype=np.float64), axis=(0, 1))
    if not 0 < energy.mean() < np.inf:
        raise ValueError("invalid training energy")
    importance = 0.5 + 0.5 * energy / energy.mean()
    data, evidence = fit(up, down, downq, train, importance, library=library)
    cases, expected = {}, {}
    for split in ("select", "audit"):
        expected[split] = [(name, v) for name in splits[split] for _, v in columns]
        for name, x in splits[split].items():
            for i, logical in columns:
                cases[name, logical] = x[:, i]
    scores = score_cases(cases, up_bf=up, down_bf=down, up_q4=base, down_q4=downq, up_lut=data)
    record = decision(scores, expected)
    record.update(physical=physical, fit=evidence, sha256=hashlib.sha256(data).hexdigest())
    if down_source is not None:
        from lut8_pair import paired_candidate
        return paired_candidate(weights, train, down_source, cases, expected, data, scores, record, pool=pool)
    return record, data


def publish(directory, base, entries, *, paired=False):
    if not entries:
        return
    digest = bytes.fromhex(base)
    if len(digest) != 32:
        raise ValueError("invalid base digest")
    temporary = directory / "weights.partial"
    with temporary.open("xb") as f:
        f.write((b"DORYLUT2" if paired else b"DORYLUT1") + digest + struct.pack("<I", len(entries)))
        for physical, data in sorted(entries.items()):
            key = struct.pack("<I", physical)
            delta = b""
            if paired:
                data, stride, delta = data
                if len(delta) % 5 or (stride not in (144, 210) if delta else stride != 0):
                    raise ValueError("invalid down patch")
                key += struct.pack("<II", stride, len(delta)//5)
            if len(data) != 20_055_040:
                raise ValueError("invalid LUT8 payload size")
            f.write(key)
            checksum = hashlib.sha256(digest + key)
            checksum.update(data)
            checksum.update(delta)
            f.write(checksum.digest())
            f.write(data)
            f.write(delta)
    os.link(temporary, directory / "weights.lut8")
    temporary.unlink()


def run(args):
    start = time.monotonic()
    args.output.mkdir(mode=0o700)
    records, accepted = [], {}
    command = [args.reader, args.bf16, args.base]
    if args.joint:
        command.append("--down-layout")
    with tempfile.TemporaryDirectory(prefix="lut8-fit-") as tmp, subprocess.Popen(
            command, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        try:
            library = build_helper(Path(tmp) / "fit.dylib")
            layout = json.loads(proc.stdout.readline())
            splits = load_splits(layout, vars(args))
            visits = layout["visits"]
            ids = sorted({p for p, _ in visits})
            if len(ids) != 23 or len(visits) != 33:
                raise ValueError("expected the two-pass Dory2 4B FFN layout")

            if args.joint:
                from lut8_pair import down_layout
                tensors = down_layout(layout, args.base.stat().st_size)

            def collect(future):
                record, data = future.result()
                p = record["physical"]
                if record["format"] == "lut8":
                    accepted[p] = data
                records.append(record)
                print(f'{time.monotonic()-start:.1f}s layer={p} format={record["format"]} '
                      f'select={record["select"]["accepted"]} audit={record["audit"]["accepted"]} '
                      f'choice={record.get("choice", record["format"])} '
                      f'fit={record["fit"]["final_relative_l2_by_visit"]}', flush=True)
                with (args.output / "progress.jsonl").open("a") as f:
                    print(json.dumps(record, allow_nan=False), file=f)

            pending = deque()
            with ThreadPoolExecutor(max_workers=args.jobs) as pool:
                for p in ids:
                    if len(pending) == args.jobs:
                        collect(pending.popleft())
                    proc.stdin.write(f"{p}\n".encode())
                    proc.stdin.flush()
                    weights = [read_matrix(proc.stdout, shape) for shape in
                               [(12288, 3072)]*2 + [(3072, 12288)]*2]
                    source = None
                    if args.joint:
                        desc = tensors[p]
                        with args.base.open("rb") as f:
                            f.seek(desc["offset"])
                            source = (f.read(desc["bytes"]), desc["kind"])
                    pending.append(pool.submit(optimize, p, visits, splits, weights, library, source, args.pool))
                    del weights
                proc.stdin.close()
                while pending:
                    collect(pending.popleft())
            if proc.wait():
                raise RuntimeError("GGUF reader failed")
        finally:
            if proc.poll() is None:
                proc.terminate()
    manifest = dict(layout=layout, splits={k: list(v) for k, v in splits.items()},
                    layers=records, selected=sorted(accepted))
    (args.output / "selection.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    publish(args.output, layout["base"], accepted, paired=args.joint)
    print(f"selected={sorted(accepted)}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("reader", "bf16", "base", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    for arg in ("train", "select", "audit"):
        parser.add_argument("--" + arg, type=Path, nargs="+", required=True)
    parser.add_argument("--joint", action="store_true", help="jointly fit native down codes and LUT8 up")
    parser.add_argument("--jobs", type=int, choices=range(1, 5), default=1)
    parser.add_argument("--pool", action="store_true", help="use a shared correction dictionary with --joint")
    args = parser.parse_args()
    if args.pool and not args.joint:
        parser.error("--pool requires --joint")
    run(args)
