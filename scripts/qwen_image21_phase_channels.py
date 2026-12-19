"""Build nested feature caches from calibration sources for the width experiment."""

import argparse
import json
from pathlib import Path
import tempfile

import mlx.core as mx
import numpy as np

from qwen_image21_finetune_yale import decoder_for
from qwen_image21_phase_carry import kernel_for, project_basis
from qwen_image21_phase_fit import CHANNELS, read_z
from qwen_image21_phase_refine import contrast
from qwen_image21_phase_student import digest


def training_covariance(fields):
    """Use only the first 72 training sources. Accumulate in double precision."""
    if fields.ndim != 4 or len(fields) != 80:
        raise ValueError("Expected 72 training and 8 validation sources")
    width = fields.shape[-1]
    total = np.zeros(width, dtype=np.float64)
    second = np.zeros((width, width), dtype=np.float64)
    n = 0
    for f in fields[:72]:
        x = f.reshape(-1, width).astype(np.float64)
        total += x.sum(axis=0)
        second += x.T @ x
        n += len(x)
    return second / n - np.outer(total / n, total / n)


def nested_basis(kernel, cov):
    """Preserve all RGB kernel directions, then order the complement by variance."""
    legacy = project_basis(kernel)
    n = kernel.shape[-1]
    if cov.shape != (n, n) or not np.isfinite(cov).all() or n < 27:
        raise ValueError("Invalid hidden covariance")
    rgb = kernel[:3].reshape(27, n).astype(np.float64)
    visible = np.linalg.svd(rgb, full_matrices=False)[2].T
    complement = np.linalg.qr(visible, mode="complete")[0][:, 27:]
    _, axes = np.linalg.eigh(complement.T @ cov @ complement)
    basis = np.concatenate([visible, complement @ axes[:, ::-1]], axis=1)
    peak = np.abs(basis).argmax(axis=0)
    basis *= np.sign(basis[peak, np.arange(n)])
    basis = basis.astype("f")
    if not np.array_equal(basis[:, :12], legacy) or not np.allclose(
        basis.T @ basis, np.eye(n), atol=2e-6, rtol=0
    ):
        raise ValueError("Nested basis failed the v7 or inverse control")
    return basis


def build(cal, legacy, dest, codec, weights):
    decode = decoder_for(codec, weights)
    kernel = kernel_for(decode, codec)
    n = kernel.shape[-1]
    if n != (144 if codec == "qwen" else 128):
        raise ValueError("Unexpected hidden channel count")
    root = legacy / codec
    sources = json.loads((root / "sources.json").read_text())
    manifest = json.loads((cal / "calibration.json").read_text())
    rows = [r for r in manifest if not r["x"] and not r["y"]]
    if len(rows) != 80 or len(set(sources)) != 80:
        raise ValueError("Incomplete calibration set")
    old = np.load(root / "fields.npy", mmap_mode="r")
    with np.load(root / "basis.npz") as params:
        orig = params["basis"]
    if not np.array_equal(orig, project_basis(kernel)):
        raise ValueError("Changed decoder output kernel")
    dest.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        fields = np.lib.format.open_memmap(
            Path(tmp) / "raw.npy", mode="w+", dtype="f", shape=(80, 192, 192, n)
        )
        for i, (row, sha) in enumerate(zip(rows, sources, strict=True)):
            key = f"c{i:03d}_0"
            path = cal / "z" / codec / (key + ".f32")
            if (
                row["key"] != key
                or row["identity"] != i
                or row["split"] != ("train" if i < 72 else "val")
                or digest(path) != sha
            ):
                raise ValueError("Source split or latent changed")
            image, act = decode(
                mx.array(read_z(path, CHANNELS[codec])[None]), return_features=True
            )
            _, y, x, _ = np.nonzero(
                np.asarray(contrast(mx.clip(image[..., :3], 0, 1))) > 0.10
            )
            with np.load(root / (key + ".npz")) as coords:
                if not np.array_equal(coords["y"], y) or not np.array_equal(
                    coords["x"], x
                ):
                    raise ValueError("Source support changed")
            baseline = np.asarray(act @ mx.array(orig))[0]
            if not np.array_equal(baseline, old[i]):
                raise ValueError("12-channel calibration field changed")
            fields[i] = np.asarray(act)[0]
            if i % 20 == 0:
                print(codec, "source", i, flush=True)
        cov = training_covariance(fields)
        basis = nested_basis(kernel, cov)
        energy = np.diag(basis.T @ cov @ basis)
        for label, width in (("ch32", 32), ("ch64", 64), ("chfull", n)):
            out = dest / label / "cache" / codec
            out.mkdir(parents=True, exist_ok=False)
            projected = np.lib.format.open_memmap(
                out / "fields.npy", mode="w+", dtype="f", shape=(80, 192, 192, width)
            )
            b = mx.array(basis[:, :width])
            for i, item in enumerate(fields):
                projected[i] = np.asarray(mx.array(item[None]) @ b)[0]
                if not np.allclose(
                    projected[i, ..., :12], old[i], rtol=2e-5, atol=2e-5
                ):
                    raise ValueError("Projection prefix drift")
                key = f"c{i:03d}_0.npz"
                (out / key).write_bytes((root / key).read_bytes())
            projected.flush()
            mean = projected[:72].mean((0, 1, 2), dtype=np.float64).astype("f")
            variance = sum(
                np.square(f.astype(np.float64) - mean).sum((0, 1))
                for f in projected[:72]
            ) / (72 * 192 * 192)
            std = np.sqrt(variance).astype("f").clip(1e-4)
            if not np.isfinite(std).all() or not np.isfinite(mean).all():
                raise ValueError("Invalid training statistics")
            np.savez(out / "basis.npz", basis=basis[:, :width], mean=mean, std=std)
            (out / "sources.json").write_text(json.dumps(sources) + "\n")
            print(
                codec,
                label,
                "variance retained at 12/width",
                float(energy[:12].sum() / energy.sum()),
                float(energy[:width].sum() / energy.sum()),
                flush=True,
            )
            del projected


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("cal", "legacy", "dest"):
        p.add_argument(name, type=Path)
    p.add_argument("codec", choices=CHANNELS)
    p.add_argument("weights", type=Path)
    build(**vars(p.parse_args()))
