#!/usr/bin/env python3
"""Replay held-out poses through the local Studio, saving native predictions for decoding."""
import argparse
import http.client
import json
from pathlib import Path

import numpy as np

from qwen_image21_scene_adapter import CHANNELS, read_tensor, rows_for


def replay(root, codec, port):
    keys = rows_for(root, "test")
    poses = {r["key"]: r for r in json.loads((root / "rows.json").read_text())}
    out = root / "native" / codec
    out.mkdir(parents=True, exist_ok=True)
    errors, timings = [], []
    size = 12 * 12 * CHANNELS[codec]
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=15)
    try:
        for order in (keys, reversed(keys)):
            for key in order:
                pose = {name: poses[key][name] for name in ("x", "y", "z", "azimuth", "elevation")}
                connection.request("POST", f"/api/scene-lab/latent/{codec}", json.dumps(pose),
                                   {"Content-Type": "application/json", "Origin": f"http://127.0.0.1:{port}"})
                response = connection.getresponse()
                raw = response.read()
                if response.status != 200 or len(raw) != size * 4:
                    raise ValueError(f"Bad Studio response for {key}: {response.status}, {len(raw)} bytes")
                timings.append(float(response.getheader("X-Scene-Ms")))
                prediction = np.frombuffer(raw, dtype="<f4")
                expected = read_tensor(root / "mlx" / codec / f"{key}.f32", (size,))
                error = float(np.max(np.abs(prediction - expected)))
                if not np.isfinite(error) or error > 1e-4:
                    raise ValueError(f"Projection mismatch for {key}: {error}")
                errors.append(error)
                path = out / f"{key}_pred.f32"
                if order is keys:
                    path.write_bytes(raw)
                elif raw != path.read_bytes():
                    raise ValueError(f"Non-deterministic projection for {key}")
    finally:
        connection.close()
    return {"codec": codec, "poses": len(keys), "replays": len(keys), "max_abs": max(errors),
            "p50_ms": float(np.median(timings)), "p95_ms": float(np.percentile(timings, 95))}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("codec", choices=CHANNELS)
    parser.add_argument("--port", type=int, default=8789)
    args = parser.parse_args()
    print(json.dumps(replay(args.root, args.codec, args.port)))
