"""Exercise a local Studio bank, checking every token independently of the compositor."""

import argparse
import hashlib
import json
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import Request, urlopen

import numpy as np

START = {"ninja": dict(x=2, y=4, z=1), "box": dict(x=18, y=15, z=2)}
MOVED = {"ninja": dict(x=17, y=3, z=1), "box": dict(x=3, y=16, z=2)}
STATES = {
    "start": START,
    "moved": MOVED,
    "hide_ninja": {"ninja": MOVED["ninja"], "box": {**MOVED["ninja"], "z": 2}},
    "return_ninja": MOVED,
    "hide_box": {"ninja": {**MOVED["box"], "z": 2}, "box": {**MOVED["box"], "z": 1}},
    "return_box": MOVED,
    "extra": {"ninja": dict(x=14, y=17, z=2), "box": dict(x=1, y=2, z=1)},
}


def request(base, action, pose=None):
    data = json.dumps(pose).encode() if pose is not None else None
    req = Request(
        base + action, data=data, headers={"Content-Type": "application/json"}
    )
    with urlopen(req, timeout=180) as response:
        body = response.read()
        if not body or len(body) != int(response.headers["Content-Length"]):
            raise ValueError(f"Truncated response for {action}")
        return body, float(response.headers["X-Scene-Ms"])


def check(condition, message):
    if not condition:
        raise ValueError(message)


def expected(bank, pose, channels, contextual):
    # Choose the frontmost owner per cell, independently of draw order.
    grid = np.empty((32, 32, channels), dtype="<u4")
    counts = dict(ninja=0, box=0, background=0)
    for y, x in np.ndindex(32, 32):
        candidates = [
            (p["z"], name == "box", name)
            for name, p in pose.items()
            if 0 <= x - p["x"] < 12 and 0 <= y - p["y"] < 12
        ]
        owner = max(candidates)[2] if candidates else "background"
        if owner != "background":
            u, v = x - pose[owner]["x"], y - pose[owner]["y"]
            if contextual:
                grid[y, x] = bank[owner + "-context"][v + 4, u + 4]
            else:
                grid[y, x] = bank[owner][v, u]
        else:
            grid[y, x] = bank["background"][y, x]
        counts[owner] += 1
    if contextual:
        # Splat each visible observation's four outer rings onto the
        # background. Form the reference in float64 before one final cast.
        total = np.zeros((32, 32))
        sums = np.zeros((32, 32, channels))
        occupied = np.zeros((32, 32), bool)
        for name, p in pose.items():
            x, y = p["x"], p["y"]
            occupied[y : y + 12, x : x + 12] = True
            if counts[name] == 0:
                continue
            code = bank[name + "-context"].view("<f4")
            for row, col in np.ndindex(20, 20):
                xx, yy = x + col - 4, y + row - 4
                if 0 <= xx < 32 and 0 <= yy < 32:
                    w = min(4, col + 1, row + 1, 20 - col, 20 - row)
                    sums[yy, xx] += code[row, col].astype("d") * w
                    total[yy, xx] += w
        sums += bank["background"].view("<f4") * np.maximum(4 - total, 0)[..., None]
        blend = (sums / np.maximum(4, total)[..., None]).astype("<f4")
        support = (~occupied) & (total > 0)
        grid[support] = blend.view("<u4")[support]
    return grid.tobytes(), counts


def verify(root, base, model, channels, contextual):
    dst = root / ("proof" if contextual else "raw") / model
    dst.mkdir(parents=True, exist_ok=True)
    endpoint = f"{base}/api/scene-lab/memory/{model}/"
    bank = {}
    for obj, n in (("ninja", 12), ("box", 12), ("background", 32)):
        file = root / "bank" / model / obj
        raw = file.with_suffix(".f32").read_bytes()
        bank[obj] = np.frombuffer(raw, dtype="<u4").reshape(n, n, channels)
        if obj != "background":
            code = (file.parent / (obj + "-context.f32")).read_bytes()
            bank[obj + "-context"] = np.frombuffer(code, dtype="<u4").reshape(
                20, 20, channels
            )
        preview = file.with_suffix(".png").read_bytes()
        check(
            request(endpoint, obj + ".png")[0] == preview,
            f"Unexpected preview for {obj}",
        )
    results = {}
    for label, pose in STATES.items():
        target, counts = expected(bank, pose, channels, contextual)
        if label.startswith("hide_"):
            check(counts[label[5:]] == 0, "The occlusion control is incomplete")
        else:
            check(counts["ninja"] == counts["box"] == 144, "Incomplete reveal")
        record = dict(pose=pose, visible_tokens=counts)
        for action, ext in (("latent", "f32"), ("decode", "png")):
            raw, elapsed = request(
                endpoint, action if contextual else "raw-" + action, pose
            )
            if action == "latent":
                check(raw == target, f"Token mismatch in {model}/{label}")
            else:
                check(raw.startswith(b"\x89PNG\r\n\x1a\n"), "Unexpected decode format")
            if label.startswith("return_"):
                check(
                    raw == (dst / f"moved.{ext}").read_bytes(),
                    f"Reveal changed {model}/{label}.{ext}",
                )
            if label == "moved" or label.startswith("hide_"):
                previous = "start" if label == "moved" else "moved"
                check(
                    raw != (dst / f"{previous}.{ext}").read_bytes(),
                    "Unresponsive scene",
                )
            (dst / f"{label}.{ext}").write_bytes(raw)
            record[action] = dict(ms=elapsed, sha256=hashlib.sha256(raw).hexdigest())
        for name, values in bank.items():
            check(
                request(endpoint, name + ".f32")[0] == values.tobytes(),
                f"Memory changed: {name}",
            )
        print(
            model,
            dst.parent.name,
            label,
            counts,
            record["latent"]["ms"],
            record["decode"]["ms"],
            flush=True,
        )
        results[label] = record
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("url")
    args = parser.parse_args()
    url = urlparse(args.url)
    if url.scheme != "http" or url.hostname not in ("127.0.0.1", "localhost"):
        parser.error("Use the local Studio URL")
    report = {
        mode: {
            model: verify(
                args.root, args.url.rstrip("/"), model, channels, mode == "context"
            )
            for model, channels in (("qwen", 64), ("ideogram", 128))
        }
        for mode in ("context", "raw")
    }
    (args.root / "proof" / "verified.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
