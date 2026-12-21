"""Decode contact-ablation latents with the pinned original DCAE-V decoder.

One latent is the minimum nonempty final tile supported by upstream's
streaming finish(). Each independent decode starts with an empty causal cache
and produces four frames. We retain the last frame for a single-still
comparison. These are reconstructions of latent interventions, not evidence
of physical contact. The causal boundary and decoder can spread changes.
"""

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np

MODEL = Path("/opt/mldata_ssd/models/hy-nomas")
SOURCE = MODEL / "upstream-a31c0fe0bcc4/hymm/models/vae/autoencoder_dcae_v.py"
SOURCE_SHA256 = "38163ebead9a6bb643d27843022c1757c45c6b8638c334a476aee5b373edf8c1"
WEIGHTS = MODEL / "dcae-v-native-decoder-ebbee483/decoder-bf16.safetensors"
WEIGHTS_SHA256 = "f53c94b06685027b8131b7f52cab519edee1e51287d93d8fdac6a17506f8881b"


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_decoder():
    import torch
    from safetensors import safe_open

    if not torch.backends.mps.is_available():
        raise RuntimeError("MPS is required")
    if sha256(SOURCE) != SOURCE_SHA256 or sha256(WEIGHTS) != WEIGHTS_SHA256:
        raise ValueError("Pinned decoder source or checkpoint mismatch")
    spec = importlib.util.spec_from_file_location("hy_contact_dcae_source", SOURCE)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    config = module.dc_ae_v_f32t4c32_config()
    if (
        config.latent_channels != 32
        or not config.use_feature_cache
        or config.decode_temporal_tile_latent_size != 10
        or config.decode_temporal_tile_overlap_factor != 0
        or config.num_pad_frames != 0
    ):
        raise ValueError("Unexpected decoder configuration")
    with torch.device("meta"):
        decoder = module.DCAEVDecoder(config.decoder)
    with safe_open(str(WEIGHTS), framework="pt", device="cpu") as f:
        if not all(k.startswith("decoder.") for k in f.keys()):
            raise ValueError("Expected decoder-only checkpoint")
        state = {k.removeprefix("decoder."): f.get_tensor(k) for k in f.keys()}
        if any(v.dtype != torch.bfloat16 for v in state.values()):
            raise ValueError("Expected BF16 decoder weights")
        decoder.load_state_dict(state, strict=True, assign=True)
    return decoder.to(device="mps", dtype=torch.bfloat16).eval()


def read_case(path):
    with np.load(path, allow_pickle=False) as data:
        views = data["views"].copy()
        points = data["points"].copy()
        feet = data["feet"].copy()
    if (
        views.shape != (3, 8, 8, 32)
        or views.dtype != np.float32
        or not np.isfinite(views).all()
    ):
        raise ValueError(f"{path}: expected finite float32 views [3,8,8,32]")
    for coords in (points, feet):
        if (
            coords.shape != (2, 2)
            or not np.issubdtype(coords.dtype, np.integer)
            or not ((coords >= 0) & (coords < 256)).all()
        ):
            raise ValueError(f"{path}: invalid post coordinates")
    if np.any(np.linalg.norm(feet.astype(float) - points, axis=1) < 20):
        raise ValueError(f"{path}: posts too short")
    return views, points, feet


def strip_change(images, points, feet):
    """Mean absolute RGB change on each central post strip, 0–255 scale."""
    y, x = np.mgrid[:256, :256]
    # Return the full intervention-by-post matrix, retaining both axes.
    matrix = np.empty((2, 2))
    for j, (p, f) in enumerate(zip(points.astype(float), feet.astype(float))):
        delta = f - p
        length = np.linalg.norm(delta)
        t = ((x - p[0]) * delta[0] + (y - p[1]) * delta[1]) / length**2
        dist = np.abs((x - p[0]) * delta[1] - (y - p[1]) * delta[0]) / length
        mask = (t >= 0.35) & (t <= 0.65) & (dist <= 8)
        if not mask.any():
            raise ValueError("Empty post strip")
        matrix[:, j] = np.abs(images[1:].astype(float) - images[0].astype(float))[
            :, mask
        ].mean(axis=(1, 2))
    return matrix


def contrast(images, points, feet):
    """Centerline vs. flanks, on the middle half of the post. RGB L2."""
    out = []
    for p, f in zip(points.astype(float), feet.astype(float), strict=True):
        delta = f - p
        normal = np.array([delta[1], -delta[0]]) / np.linalg.norm(delta)
        centers = p + np.linspace(0.25, 0.75, 51)[:, None] * delta

        def sample(offset):
            xy = np.rint(centers + offset * normal).astype(int)
            if (xy < 0).any() or (xy >= 256).any():
                raise ValueError("Contrast strip outside the image")
            return images[:, xy[:, 1], xy[:, 0]].astype(float)

        out.append(
            np.linalg.norm(sample(0) - 0.5 * (sample(-19) + sample(19)), axis=-1).mean(
                -1
            )
        )
    return np.array(out).T


def analyze(path):
    rows = []
    for file in sorted(path.glob("*.npz")):
        _, points, feet = read_case(file)
        images = np.load(file.with_suffix(".npy"))
        if images.shape != (3, 256, 256, 3) or images.dtype != np.uint8:
            raise ValueError("Invalid decoded frames")
        mae = strip_change(images, points, feet)
        level = contrast(images, points, feet)
        rows.append(dict(id=file.stem, mae=mae.tolist(), contrast=level.tolist()))
    if len(rows) != 10:
        raise ValueError("Expected ten reconstruction controls")
    (path / "measurements.json").write_text(
        json.dumps(rows, indent=2, allow_nan=False) + "\n"
    )


def decode_case(decoder, views):
    import torch

    images = []
    with torch.inference_mode():
        for view in views:
            # HWC -> BCTHW. No scaling is applied to raw encoder latents.
            z = torch.from_numpy(view.copy()).permute(2, 0, 1)[None, :, None]
            z = z.to(device="mps", dtype=torch.bfloat16).contiguous()
            decoded = decoder(z, {}, "decoder.")
            if tuple(decoded.shape) != (1, 3, 4, 256, 256):
                raise ValueError(f"Unexpected decoder output {tuple(decoded.shape)}")
            last = decoded[0, :, -1].float().cpu().permute(1, 2, 0).numpy()
            if not np.isfinite(last).all():
                raise ValueError("Nonfinite decoder output")
            images.append(np.rint(np.clip((last + 1) * 127.5, 0, 255)).astype(np.uint8))
            del decoded, z
    return np.stack(images)


def prepare(path):
    from hy_contact_probe import inputs

    root = path.parent
    jobs = {k: (j, d) for k, j, d in inputs(root)}
    path.mkdir(exist_ok=False)
    for row in json.loads((root / "labels.json").read_text()):
        if row["pair"] in {
            "near-00",
            "remote-00",
            "decoy-00",
            "photo-00-mount",
            "photo-02-mount",
        }:
            job, (views, _, _) = jobs[row["key"]]
            np.savez(
                path / (row["id"] + ".npz"),
                views=views[:3].reshape(3, 8, 8, 32),
                points=job["points"],
                feet=job["feet"],
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, help="Directory containing input NPZ files")
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument(
        "--analyze", action="store_true", help="Measure the ten decoded controls"
    )
    args = parser.parse_args()
    if args.analyze:
        return analyze(args.path)
    if args.prepare:
        prepare(args.path)
    files = sorted(args.path.glob("*.npz"))
    if not files:
        parser.error("No NPZ inputs found")
    for path in files:
        if path.with_suffix(".npy").exists():
            raise FileExistsError(path.with_suffix(".npy"))
        read_case(path)
    decoder = load_decoder()
    for path in files:
        views, points, feet = read_case(path)
        images = decode_case(decoder, views)
        np.save(path.with_suffix(".npy"), images, allow_pickle=False)
        matrix = strip_change(images, points, feet)
        print(
            f"{path.name} RGB MAE cutA local={matrix[0, 0]:.3f} opposite={matrix[0, 1]:.3f}; "
            f"cutB local={matrix[1, 1]:.3f} opposite={matrix[1, 0]:.3f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
