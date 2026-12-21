"""Encode one still per request. No access to timeline, candidates or labels."""

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image
import torch

import hy_nomas_scene_response as scene


def requests(root):
    rows = json.loads((root / "queries.json").read_text())
    for key, r in rows.items():
        if (
            set(r) != {"image", "grab"}
            or hashlib.sha256(json.dumps(r, sort_keys=True).encode()).hexdigest()[:16]
            != key
        ):
            raise ValueError("Only the first still and grab are allowed")
        path = Path(r["image"])
        if hashlib.sha256(path.read_bytes()).hexdigest() != path.stem:
            raise ValueError("Image checksum mismatch")
        g = np.asarray(r["grab"])
        if g.shape != (2,) or not np.all((g >= 0) & (g < 256)):
            raise ValueError("Invalid grab")
    return rows


def pixels(path):
    with Image.open(path) as im:
        if im.size != (256, 256) or im.mode != "RGB":
            raise ValueError("Expected a single 256x256 RGB still")
        return np.asarray(im).copy()


def static_input(rgb):
    x = torch.from_numpy(rgb.astype(np.float32) / 127.5 - 1).permute(2, 0, 1)
    return x[None, :, None].repeat(1, 1, 4, 1, 1)


@torch.inference_mode()
def encode(root, device):
    rows = requests(root)
    out = root / "encodings"
    out.mkdir(exist_ok=False)
    scene.ref._install_upstream_modules(scene.UPSTREAM)
    encoder = scene.load_encoder(device)
    paths = sorted({r["image"] for r in rows.values()})
    start = time.monotonic()
    for i, path in enumerate(paths + paths[:1]):
        x = static_input(pixels(path)).to(device=device, dtype=torch.bfloat16)
        z = encoder(x)
        if tuple(z.shape) != (1, 32, 1, 8, 8):
            raise ValueError(f"Unexpected encoding {z.shape}")
        field = z[0, :, 0].permute(1, 2, 0).float().cpu().numpy()
        if not np.isfinite(field).all():
            raise ValueError("Nonfinite DCAE encoding")
        f = out / (Path(path).stem + ".npy")
        if i == len(paths):
            if np.load(f).tobytes() != field.tobytes():
                raise ValueError("DCAE replay mismatch")
            print("DCAE replay exact")
        else:
            np.save(f, field)
            print(
                f"Still {i + 1}/{len(paths)} {time.monotonic() - start:.2f}s",
                flush=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--device", default="mps")
    args = parser.parse_args()
    encode(args.root, torch.device(args.device))
