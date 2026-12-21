#!/usr/bin/env python3
"""CPU float32 Qwen4 vision reference for MLX-layout BF16 checkpoints.

Inputs are already sized images with dimensions divisible by 32. RGBA is
composited over white. Taps are little-endian float32, in packed spatial
2x2 order. This is a float32 mathematical reference, without intermediate
BF16 rounding. Comparison rejects a tap above the specified relative RMS threshold.
"""

import argparse
import json
import math
import mmap
import os
from pathlib import Path
import struct

# Set before importing numerical libraries.
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

torch.set_num_threads(4)
torch.set_num_interop_threads(1)


class Checkpoint:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.index = json.loads(
            (self.directory / "model.safetensors.index.json").read_text()
        )["weight_map"]
        self.files = {}

    def tensor(self, name):
        key = "vision_tower." + name
        shard = self.index[key]
        if shard not in self.files:
            with (self.directory / shard).open("rb") as f:
                data = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_COPY)
            size = struct.unpack_from("<Q", data)[0]
            self.files[shard] = data, json.loads(data[8 : 8 + size]), 8 + size
        data, header, start = self.files[shard]
        info = header[key]
        assert info["dtype"] == "BF16", (key, info["dtype"])
        a, b = info["data_offsets"]
        # Copy before conversion so the returned tensor owns its storage.
        return (
            torch.frombuffer(
                data, dtype=torch.bfloat16, count=(b - a) // 2, offset=start + a
            )
            .reshape(info["shape"])
            .float()
        )


def save_tap(out, stem, suffix, x):
    a = x.detach().contiguous().numpy().astype("<f4", copy=False)
    a.tofile(out / (stem + "." + suffix + ".f32"))


def prepare(path):
    im = Image.open(path).convert("RGBA")
    background = Image.new("RGBA", im.size, (255, 255, 255, 255))
    rgb = np.asarray(
        Image.alpha_composite(background, im).convert("RGB"), dtype=np.float32
    )
    h, w = rgb.shape[:2]
    if h % 32 or w % 32:
        raise ValueError("Image dimensions must be divisible by 32")
    gh, gw = h // 16, w // 16
    x = torch.from_numpy((rgb - 127.5) / 127.5)
    # [group_y, group_x, inner_y, inner_x, patch_y, patch_x, channel]
    x = x.reshape(gh // 2, 2, 16, gw // 2, 2, 16, 3).permute(0, 3, 1, 4, 2, 5, 6)
    x = x.reshape(gh * gw, 16, 16, 3)
    # MLX Conv3d kernel uses [output, time, y, x, channel].
    x = x[:, None].expand(-1, 2, -1, -1, -1).reshape(gh * gw, -1)
    coords = [
        (y + dy, z + dx)
        for y in range(0, gh, 2)
        for z in range(0, gw, 2)
        for dy in range(2)
        for dx in range(2)
    ]
    return x, torch.tensor(coords, dtype=torch.long), gh, gw


def position(table, coords, gh, gw):
    side = math.isqrt(table.shape[0])
    assert side * side == table.shape[0]
    y = torch.linspace(0, side - 1, gh)[coords[:, 0]]
    x = torch.linspace(0, side - 1, gw)[coords[:, 1]]
    y0, x0 = y.long(), x.long()
    y1, x1 = (y0 + 1).clamp(max=side - 1), (x0 + 1).clamp(max=side - 1)
    dy, dx = (y - y0)[:, None], (x - x0)[:, None]
    return (
        table[y0 * side + x0] * (1 - dy) * (1 - dx)
        + table[y0 * side + x1] * (1 - dy) * dx
        + table[y1 * side + x0] * dy * (1 - dx)
        + table[y1 * side + x1] * dy * dx
    )


def encode(model, image, out):
    config = json.loads((model.directory / "config.json").read_text())["vision_config"]
    assert (
        config["hidden_size"],
        config["num_heads"],
        config["depth"],
        config["patch_size"],
        config["spatial_merge_size"],
        config["temporal_patch_size"],
    ) == (1152, 16, 27, 16, 2, 2)
    x, coords, gh, gw = prepare(image)
    t = model.tensor
    stem = image.stem
    out.mkdir(parents=True, exist_ok=True)
    x = F.linear(
        x, t("patch_embed.proj.weight").reshape(1152, -1), t("patch_embed.proj.bias")
    )
    x = x + position(t("pos_embed.weight"), coords, gh, gw)
    save_tap(out, stem, "input", x)

    # Each spatial axis contributes 18 frequencies. Rotation pairs the
    # first and second halves of each 72-dimensional head.
    freq = 10000.0 ** (-torch.arange(0, 36, 2, dtype=torch.float32) / 36)
    angles = torch.cat((coords[:, 0:1] * freq, coords[:, 1:2] * freq), dim=-1)
    cos, sin = angles.cos()[None], angles.sin()[None]

    def rotate(a):
        first, second = a[..., :36], a[..., 36:]
        return torch.cat(
            (first * cos - second * sin, second * cos + first * sin), dim=-1
        )

    def linear(a, prefix):
        return F.linear(a, t(prefix + ".weight"), t(prefix + ".bias"))

    def norm(a, prefix):
        return F.layer_norm(
            a, (a.shape[-1],), t(prefix + ".weight"), t(prefix + ".bias"), 1e-6
        )

    for i in range(27):
        p = f"blocks.{i}."
        qkv = linear(norm(x, p + "norm1"), p + "attn.qkv").reshape(-1, 3, 16, 72)
        q, k, v = qkv.permute(1, 2, 0, 3).unbind(0)
        q, k = rotate(q), rotate(k)
        scores = (q @ k.transpose(-1, -2)) * (72**-0.5)
        attn = (scores.softmax(dim=-1) @ v).transpose(0, 1).reshape(-1, 1152)
        x = x + linear(attn, p + "attn.proj")
        h = linear(norm(x, p + "norm2"), p + "mlp.linear_fc1")
        h = F.gelu(h, approximate="tanh")
        x = x + linear(h, p + "mlp.linear_fc2")
        save_tap(out, stem, f"layer{i}", x)
    x = norm(x, "merger.norm").reshape(-1, 4608)
    x = F.gelu(linear(x, "merger.linear_fc1"), approximate="none")
    x = linear(x, "merger.linear_fc2")
    save_tap(out, stem, "merged", x)


def compare(reference, native, stem, max_relative_rms=5e-5):
    if not 0 < max_relative_rms < 1:
        raise ValueError("expected a relative RMS limit between 0 and 1")
    rows = None
    for suffix in ["input"] + [f"layer{i}" for i in range(27)] + ["merged"]:
        name = stem + "." + suffix + ".f32"
        a = np.fromfile(reference / name, dtype="<f4")
        b = np.fromfile(native / name, dtype="<f4")
        if rows is None:
            rows = a.size // 1152
        expected = (rows // 4) * 2048 if suffix == "merged" else rows * 1152
        if rows % 4 or a.size != expected or a.size != b.size or not a.size:
            raise ValueError(f"{name}: element count {a.size} vs {b.size}")
        a, b = a.astype(np.float64), b.astype(np.float64)
        d = b - a
        if not np.isfinite(d).all():
            raise ValueError(f"{name}: nonfinite values")
        rms = np.sqrt(np.mean(d * d))
        relative = rms / max(np.sqrt(np.mean(a * a)), 1e-30)
        cosine = np.dot(a, b) / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-30)
        print(
            f"{suffix:8s} max={np.max(np.abs(d)):.6g} rms={rms:.6g} rel_rms={relative:.6g} cosine={cosine:.9f}"
        )
        if relative > max_relative_rms:
            raise ValueError(
                f"{name}: relative RMS {relative} exceeds {max_relative_rms}"
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("encode")
    run.add_argument("--model", type=Path, required=True)
    run.add_argument("--out", type=Path, required=True)
    run.add_argument("images", type=Path, nargs="+")
    cmp = sub.add_parser("compare")
    cmp.add_argument("--reference", type=Path, required=True)
    cmp.add_argument("--native", type=Path, required=True)
    cmp.add_argument("--stem", required=True)
    cmp.add_argument("--max-relative-rms", type=float, default=5e-5)
    args = parser.parse_args()
    with torch.inference_mode():
        if args.command == "encode":
            model = Checkpoint(args.model)
            for image in args.images:
                encode(model, image, args.out)
                print(f"Wrote reference taps for {image}", flush=True)
        else:
            compare(args.reference, args.native, args.stem, args.max_relative_rms)


if __name__ == "__main__":
    main()
