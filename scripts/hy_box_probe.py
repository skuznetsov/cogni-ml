"""Drive a small part of a future HyNomas slot from a single still."""

import argparse
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

import hy_nomas_scene_response as scene
from hy_box_panel import JOINTS, render
from hy_nomas_scene_rank import SegmentAttention, time_vector
from hy_pivot_encode import static_input

MOVES = (0, 64, -32, -80)
SEEDS = (9017, 35161, 23173, 49139)
SHAPE = (16, 16, 32)


def digest(a):
    return hashlib.sha256(a.tobytes()).hexdigest()


@torch.inference_mode()
def prepare(root):
    folder = root / "sources"
    folder.mkdir(parents=True, exist_ok=False)
    encoder = scene.load_encoder("mps")
    manifest = []
    start = time.monotonic()
    for i, seed in enumerate(SEEDS):
        for link in JOINTS:
            image = render(i, link)
            key = digest(image)
            Image.fromarray(image).save(folder / f"{key}.png")
            x = static_input(image).to("mps", dtype=torch.bfloat16)
            z = encoder(x)
            if tuple(z.shape) != (1, 32, 1, 16, 16):
                raise ValueError(z.shape)
            a = z[0, :, 0].permute(1, 2, 0).float().cpu().numpy()
            if not np.isfinite(a).all():
                raise ValueError("Nonfinite history")
            np.save(folder / f"{key}.npy", a)
            manifest.append(dict(image=key, encoding=digest(a), seed=seed))
            print(
                len(manifest), key[:9], round(time.monotonic() - start, 2), flush=True
            )
    (folder / "queries.json").write_text(json.dumps(manifest, indent=2) + "\n")


def read_sources(root):
    folder = root / "sources"
    manifest = json.loads((folder / "queries.json").read_text())
    if len(manifest) != 12 or len({r["image"] for r in manifest}) != 12:
        raise ValueError("Expected twelve distinct stills")
    sources = []
    for row in manifest:
        key = row["image"]
        if (
            set(row) != {"image", "encoding", "seed"}
            or len(key) != 64
            or any(c not in "0123456789abcdef" for c in key)
        ):
            raise ValueError("Unexpected source fields")
        z = np.load(folder / f"{key}.npy", allow_pickle=False)
        if (
            z.shape != SHAPE
            or z.dtype != np.float32
            or not np.isfinite(z).all()
            or digest(z) != row["encoding"]
        ):
            raise ValueError("Bad encoding")
        sources.append(z)
    return manifest, np.stack(sources)


def grip(z, dx):
    """Translate a small local target only. Never erase the source or set B."""
    if dx not in MOVES or z.shape != SHAPE:
        raise ValueError("Bad command or source")
    center = 4 + dx / 32
    cols = int(np.ceil(center)) + np.arange(-1, 2)
    x = cols - dx / 32
    left = np.floor(x).astype(int)
    t = (x - left).astype(np.float32)[:, None]
    mask = np.zeros(SHAPE[:2] + (1,), dtype=bool)
    target = np.zeros_like(z)
    mask[7:10, cols] = True
    target[7:10, cols] = (1 - t) * z[7:10, left] + t * z[7:10, left + 1]
    return mask, target


def body(z, dx, *, rim=False):
    """Drive the left visible body up to the contact boundary, never across it."""
    if dx not in MOVES or z.shape != SHAPE:
        raise ValueError("Bad command or source")
    target = np.zeros_like(z)
    mask = np.zeros((*z.shape[:2], 1), bool)
    ys = slice(5, 11) if rim else slice(6, 10)
    for col in range(8):
        x = col - dx / 32
        if 3 <= col < 8 or 2.5 <= x < 7.5:
            mask[ys, col] = True
            if 2.5 <= x < 7.5:
                x = np.clip(x, 3, 7)
                a, b = int(np.floor(x)), int(np.ceil(x))
                target[ys, col] = (1 - (x - a)) * z[ys, a] + (x - a) * z[ys, b]
            else:
                # Sample exposed table from the left (rim) or below (interior).
                target[ys, col] = z[ys, 1] if rim else z[11:15, col]
    return mask, target


def outline(z, dx):
    return body(z, dx, rim=True)


def inputs(rows, sources, driver=grip):
    eps, masks, targets = [], [], []
    for row, z in zip(rows, sources, strict=True):
        noise = np.random.default_rng(row["seed"]).standard_normal(
            SHAPE, dtype=np.float32
        )
        for dx in MOVES:
            mask, target = driver(z, dx)
            eps.append(noise)
            masks.append(mask)
            targets.append(target)
    return tuple(np.stack(v) for v in (eps, masks, targets))


def schedule():
    u = np.linspace(1, 0, 9, dtype=np.float32)
    return (5 * u / (1 + 4 * u)).tolist()


def intervene(x, eps, mask, target, s):
    return torch.where(mask, (1 - s) * target + s * eps, x)


@torch.inference_mode()
def sample(root, stage="sample"):
    anchored = stage in ("anchored", "outline")
    rows, z = read_sources(root)
    eps, mask, target = inputs(rows, z)
    if stage == "outline":
        eps, mask, target = inputs(rows, z, outline)
    elif anchored:
        other = inputs(rows, z, body)
        eps, mask, target = (
            np.concatenate((left, right))
            for left, right in zip((eps, mask, target), other)
        )
    folder = root / (stage if anchored else "sampler")
    folder.mkdir(exist_ok=False)
    np.savez(folder / "inputs.npz", eps=eps, mask=mask, target=target, z=z)
    device = torch.device("mps")
    eps, mask, target = [
        torch.from_numpy(v).reshape(len(v), 256, -1).to(device)
        for v in (eps, mask, target)
    ]
    owners = torch.arange(len(z), device=device).repeat_interleave(len(MOVES))
    if anchored:
        if stage == "anchored":
            owners = owners.repeat(2)
        initial = (
            torch.from_numpy(z).to(device).reshape(-1, 256, 32).index_select(0, owners)
        )
        x = 0.65 * initial + 0.35 * eps
    else:
        x = eps
    sigmas = [0.35, 0.0] if anchored else schedule()
    with denoiser(z, keep=not anchored) as predict:
        for step, (s, s2) in enumerate(zip(sigmas, sigmas[1:])):
            first = step == 0
            # All four commands have identical input at sigma=1.
            xt = intervene(x, eps, mask, target, s)
            shared = first and not anchored
            if shared:
                xt = xt[:: len(MOVES)].contiguous()
            x = predict(xt, None if shared else owners, s, s2)
            if shared:
                x = x.index_select(0, owners)
            arr = x.reshape(-1, *SHAPE).cpu().numpy()
            if not np.isfinite(arr).all():
                raise ValueError("Nonfinite ODE result")
            np.save(folder / f"step-{step + 1}.npy", arr)
            print("step", step + 1, s, s2, float(arr.std()), digest(arr), flush=True)


@contextmanager
def denoiser(z, *, keep):
    """Share one frozen history across calls. An observer sees only the future."""
    device = torch.device("mps")
    helpers = scene.ref._install_upstream_modules(scene.UPSTREAM)
    cos, sin = helpers[-1].get_nd_rotary_pos_embed(
        [16, 56, 56], (2, 16, 16), theta=256, use_real=True, device=device
    )
    ropes = [(c.reshape(2, 256, -1)) for c in (cos, sin)]
    past, future = [tuple(c[i] for c in ropes) for i in (0, 1)]
    w = scene.weight("img_in.proj.weight", device).reshape(2048, 32)
    b = scene.weight("img_in.proj.bias", device)
    h = F.linear(torch.from_numpy(z).to(device).reshape(-1, 256, 32), w, b)
    ht = torch.zeros((len(z), 1, 2048), device=device)
    vec0 = time_vector(0, device).expand(len(z), -1)
    adapter = SegmentAttention()
    old = scene.block_adapter
    scene.block_adapter = adapter
    blocks, memories = [], []
    start = time.monotonic()

    def predict(xt, owners, s, s2, observe=None, *, patch=None):
        nonlocal h, ht
        first = not memories
        if not first and not keep:
            raise RuntimeError("This denoiser was created for one evaluation")
        step = predict.count
        predict.count += 1
        f = F.linear(xt, w, b)
        ft = torch.zeros((len(f), 1, 2048), device=device)
        vec = time_vector(s * 1000, device)
        for index in range(54):
            if patch is not None:
                f = patch(f)
            if first:
                block = scene.make_block(index, helpers, device).bfloat16()
                if keep:
                    blocks.append(block)
            else:
                block = blocks[index]
            # Only block parameters are stored rounded. Compute in FP32.
            weights = {name: p.float() for name, p in block.named_parameters()}
            if first:
                adapter.read_history = False
                h, ht = torch.func.functional_call(
                    block,
                    weights,
                    (h, ht, vec0, vec0),
                    dict(freqs_cis=past, text_mask=None),
                )
                memories.append(adapter.history)
            adapter.read_history = True
            pieces = []
            middle = []

            def tap(module, args):
                middle.append(args[0])

            handle = block.img_norm2.register_forward_pre_hook(tap) if observe else None
            for off in range(0, len(f), 12):
                sl = slice(off, off + 12)
                adapter.history = (
                    memories[index]
                    if owners is None
                    else tuple(v.index_select(0, owners[sl]) for v in memories[index])
                )
                time_emb = vec.expand(len(f[sl]), -1)
                pieces.append(
                    torch.func.functional_call(
                        block,
                        weights,
                        (f[sl], ft[sl], time_emb, time_emb),
                        dict(freqs_cis=future, text_mask=None),
                    )
                )
            if handle:
                handle.remove()
                if len(middle) != len(pieces):
                    raise ValueError("Residual hook count mismatch")
                observe(index, f, torch.cat(middle), torch.cat([a for a, _ in pieces]))
            f, ft = [torch.cat(part, dim=0) for part in zip(*pieces)]
            adapter.history = None
            del pieces, weights
            if index % 9 == 8 or index == 0:
                torch.mps.synchronize()
                print(
                    step + 1,
                    index + 1,
                    round(time.monotonic() - start, 2),
                    round(torch.mps.driver_allocated_memory() / 2**30, 2),
                    flush=True,
                )
        shift, scale = scene.linear(
            F.silu(vec), "final_layer.adaLN_modulation.1", device
        ).chunk(2, -1)
        norm = F.layer_norm(f, (2048,), eps=1e-6)
        v = scene.linear(
            norm * (1 + scale[:, None]) + shift[:, None],
            "final_layer.linear",
            device,
        )
        x = xt + (s2 - s) * v
        return x

    predict.count = 0
    try:
        yield predict
    finally:
        scene.block_adapter = old


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "sample", "anchored", "outline"])
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    if args.stage == "prepare":
        prepare(args.root)
    else:
        sample(args.root, args.stage)
