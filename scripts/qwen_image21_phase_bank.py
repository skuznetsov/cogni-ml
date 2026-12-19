"""Build an isolated source-only calibration set for the frozen phase teacher."""

import argparse
import hashlib
import json
from pathlib import Path
import random
import shutil


def schedule(codec):
    if codec not in ("qwen", "ideogram"):
        raise ValueError("Unknown codec")
    rng = random.Random(3907)
    ids = list(range(0, 72, 5))
    ids.extend(rng.sample([i for i in range(72) if i % 5], 40 - len(ids)))
    rng.shuffle(ids)
    train = [(axis, d) for axis in "xy" for d in [*range(1, 16), -1, -4, -7, -10, -14]]
    valid = [(axis, d) for d in (2, 6, 11, -13) for axis in "xy"]
    for i, (axis, d) in zip(ids + list(range(72, 80)), train + valid, strict=True):
        if codec == "ideogram" and d == 8:
            d = 7 if axis == "x" else 9
        yield dict(
            key=f"c{i:03d}_0",
            identity=i,
            split="train" if i < 72 else "val",
            dx=d if axis == "x" else 0,
            dy=d if axis == "y" else 0,
        )


def build(cal, dest, codec):
    rows = list(schedule(codec))
    manifest = json.loads((cal / "calibration.json").read_text())
    bank = {r["key"]: r for r in manifest}
    if len(bank) != len(manifest):
        raise ValueError("Duplicate calibration keys")
    out = dest / "z" / codec
    out.mkdir(parents=True, exist_ok=False)
    for row in rows:
        key = row["key"]
        src = bank[key]
        if src["x"] or src["y"] or any(src[k] != row[k] for k in ("identity", "split")):
            raise ValueError("Expected original, disjoint calibration identities")
        f = cal / "z" / codec / (key + ".f32")
        row["sha256"] = hashlib.sha256(f.read_bytes()).hexdigest()
        shutil.copyfile(f, out / (key + "_a.f32"))
    (dest / "rows.json").write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cal", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("codec", choices=("qwen", "ideogram"))
    a = p.parse_args()
    build(a.cal, a.dest, a.codec)
