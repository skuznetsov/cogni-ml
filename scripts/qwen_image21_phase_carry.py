"""Source-only decoder activation cache and exact subtoken feature transport."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import time

import mlx.core as mx
import numpy as np

from qwen_image21_finetune_yale import decoder_for
from qwen_image21_phase_fit import CHANNELS, read_z
from qwen_image21_phase_refine import contrast
from qwen_image21_phase_student import Source, digest


def project_basis(kernel):
    """Keep 12 hidden directions relevant to the three color output kernels."""
    if kernel.ndim != 4 or kernel.shape[0] not in (3, 4) or kernel.shape[1:3] != (3, 3):
        raise ValueError("Expected RGB or RGBA output projection in OHWI order")
    taps = kernel[:3].reshape(27, -1).astype(np.float64)
    basis = np.linalg.svd(taps, full_matrices=False)[2][:12].T
    peak = np.abs(basis).argmax(axis=0)
    return (basis * np.sign(basis[peak, np.arange(12)])).astype("f")


def kernel_for(decode, codec):
    if codec == "qwen":
        return np.asarray(decode.w["decoder.conv_out.weight"])
    return np.asarray(decode.convs["decoder.conv_out"][0])


def shift(field, dx, dy):
    """Gather source features at (x-dx,y-dy), extending the nearest edge."""
    if (dx and dy) or not all(type(i) is int for i in (dx, dy)):
        raise ValueError("Expected an integer axial offset")
    if field.ndim != 4:
        raise ValueError("Expected a batched feature field")
    axis = 2 if dx else 1
    n = field.shape[axis]
    delta = dx or dy
    if abs(delta) >= n:
        raise ValueError("No overlap")
    if not delta:
        return field
    idx = mx.clip(mx.arange(n) - delta, 0, n - 1)
    return mx.take(field, idx, axis=axis)


@dataclass
class Cache:
    source: Source
    field: mx.array


def prepare(z, decode, basis, *, verify=False):
    """Tap the same single source decode used to locate active tokens."""
    x = mx.array(z[None])
    image, act = decode(x, return_features=True)
    if verify:
        plain = np.asarray(decode(x))
        if plain.tobytes() != np.asarray(image).tobytes():
            raise ValueError("Decoder tap changed the source")
    field = act @ mx.array(basis)
    if field.shape != (1, 192, 192, basis.shape[1]) or basis.shape[1] not in (
        12,
        32,
        64,
        act.shape[-1],
    ):
        raise ValueError("Unexpected feature geometry")
    rgb = mx.clip(image[..., :3], 0, 1)
    _, y, u, _ = np.nonzero(np.asarray(contrast(rgb)) > 0.10)
    mx.eval(field)
    return Cache(Source(z, y, u), field)


def calibration(cal, output, codec, weights):
    """Cache only the 80 unshifted calibration sources. Keep splits separate."""
    out = output / codec
    out.mkdir(parents=True, exist_ok=False)
    decode = decoder_for(codec, weights)
    basis = project_basis(kernel_for(decode, codec))
    manifest = json.loads((cal / "calibration.json").read_text())
    keys = [f"c{i:03d}_0" for i in range(80)]
    rows = [r for r in manifest if not r["x"] and not r["y"]]
    if [r["key"] for r in rows] != keys or any(
        r["identity"] != i or r["split"] != ("train" if i < 72 else "val")
        for i, r in enumerate(rows)
    ):
        raise ValueError("Calibration identities changed")
    fields, hashes = [], []
    started = time.monotonic()
    for i, key in enumerate(keys):
        f = cal / "z" / codec / (key + ".f32")
        z = read_z(f, CHANNELS[codec])
        item = prepare(z, decode, basis, verify=i == 0)
        hashes.append(digest(f))
        fields.append(np.asarray(item.field[0]))
        np.savez(out / (key + ".npz"), y=item.source.y, x=item.source.x)
        if i % 20 == 0:
            print(codec, i, time.monotonic() - started, flush=True)
    fields = np.stack(fields)
    if len(set(hashes)) != len(keys) or not np.isfinite(fields).all():
        raise ValueError("Repeated or invalid calibration sources")
    mean = fields[:72].mean((0, 1, 2), dtype=np.float64).astype("f")
    std = fields[:72].std((0, 1, 2), dtype=np.float64).astype("f").clip(1e-4)
    np.savez(out / "basis.npz", basis=basis, mean=mean, std=std)
    np.save(out / "fields.npy", fields)
    (out / "sources.json").write_text(json.dumps(hashes) + "\n")
    print(codec, fields.shape, std, time.monotonic() - started, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cal", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("codec", choices=CHANNELS)
    parser.add_argument("weights", type=Path)
    args = parser.parse_args()
    calibration(args.cal, args.output, args.codec, args.weights)
