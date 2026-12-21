"""Record signed drag and rigid-motion probes of frozen single-still HyNomas."""

import argparse
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F

import hy_nomas_scene_response as scene
from hy_contact_probe import inputs
from hy_drag_probe import DRAG, Tap
from hy_nomas_scene_rank import time_vector
from hy_pivot_probe import BLOCKS

ANGLE = 0.035
SHIFT = 0.06
GRID = np.stack(np.meshgrid(np.arange(8), np.arange(8)), -1).reshape(-1, 2) + 0.5
VIEWS = 13


def geometry(job):
    """Cell units, with the same non-grab readout region for both candidates."""
    p = np.array(job["points"], float) / 32
    g = np.array(job["grab"], float) / 32
    vertices = np.vstack((p, g))
    edges = np.roll(vertices, -1, axis=0) - vertices
    if not (np.linalg.norm(edges, axis=1) > 1e-6).all():
        raise ValueError("Coincident pivot or grab")
    delta = GRID[:, None] - vertices
    u = ((delta * edges).sum(-1) / (edges * edges).sum(-1)).clip(0, 1)
    keep = np.linalg.norm(delta - u[..., None] * edges, axis=-1).min(-1) <= 1.25
    j = int(g[0]) + 8 * int(g[1])
    keep[j] = False
    if keep.sum() < 3:
        raise ValueError("Insufficient common sites")
    return p, g, j, keep


def sample(base, xy):
    """Bilinear inverse sampling at cell-center coordinates, clamped at edges."""
    xy = np.clip(xy - 0.5, 0, 7)
    x, y = ij = xy.astype(int).T
    dx, dy = (xy.T - ij)[:, :, None]
    xx, yy = np.minimum(ij + 1, 7)
    return (1 - dy) * ((1 - dx) * base[y * 8 + x] + dx * base[y * 8 + xx]) + dy * (
        (1 - dx) * base[yy * 8 + x] + dx * base[yy * 8 + xx]
    )


def interventions(base, job):
    """Clean, signed local x/y, then remote rotations A/B and translations x/y."""
    p, _, j, keep = geometry(job)
    grad = -np.stack(
        [np.gradient(base.reshape(8, 8, 32), axis=ax)[divmod(j, 8)] for ax in (1, 0)]
    )
    steps = DRAG / np.linalg.norm(grad, axis=-1)
    if not np.all((steps > 0) & (steps <= 1)):
        raise ValueError("Invalid drag step")
    a = np.repeat(base[None], VIEWS, axis=0)
    for offset, sign in enumerate((1, -1)):
        a[1 + offset : 5 : 2, j] += (sign * steps[:, None]) * grad
        angle = sign * ANGLE
        c, s = np.cos(angle), np.sin(angle)
        for i in range(2):
            src = (GRID - p[i]) @ np.array([[c, -s], [s, c]]) + p[i]
            a[5 + 2 * i + offset, keep] = sample(base, src[keep])
            a[9 + 2 * i + offset, keep] = sample(
                base, GRID[keep] - sign * SHIFT * np.eye(2)[i]
            )
    return a, keep, steps


def vectors(x):
    """Per-site translation tangents and six signed response vectors."""
    a = x.reshape(-1, VIEWS, 64, x.shape[-1])
    z = a[:, 0].reshape(-1, 8, 8, x.shape[-1])

    def tangent(axis):
        # One-sided at boundaries, centered inside. Positive motion samples left/up.
        f = z.swapaxes(1, axis)
        d = torch.cat(
            (
                f[:, :1] - f[:, 1:2],
                (f[:, :-2] - f[:, 2:]) * 0.5,
                f[:, -2:-1] - f[:, -1:],
            ),
            1,
        )
        return d.swapaxes(1, axis).flatten(1, 2)

    d = (a[:, 1::2] - a[:, 2::2]) * 0.5
    return torch.stack(
        (
            tangent(2),
            tangent(1),
            d[:, 0],
            d[:, 1],
            d[:, 2] / ANGLE,
            d[:, 3] / ANGLE,
            d[:, 4] / SHIFT,
            d[:, 5] / SHIFT,
        ),
        2,
    )


def gram(x, check=False):
    v = vectors(x)
    out = (v @ v.transpose(-1, -2)) / v.shape[-1]
    if check:
        a = v[0].cpu().double().numpy()
        expected = (a @ a.swapaxes(-1, -2)) / a.shape[-1]
        norm = np.sqrt(expected.diagonal(axis1=1, axis2=2).clip(1e-30))
        err = (
            np.abs(out[0].cpu().numpy() - expected)
            / norm[:, :, None]
            / norm[:, None, :]
        )
        if not err.max() < 2e-5:
            raise ValueError(f"Invalid Gram product {err.max()}")
        print(f"CPU reference max normalized dot error {err.max():.3g}")
    return out


class RotationTap(Tap):
    def measure(self, before, after, check):
        gates = self.mod.chunk(6, -1)
        att = self.proj * gates[2][:, None]
        ffn = self.mlp * gates[5][:, None]
        err = (before + att + ffn - after).abs().amax()
        return torch.stack([gram(x, check) for x in (att, ffn)], 1), err


def verify(a, err):
    if err != 0 or not np.isfinite(a).all():
        raise ValueError(f"Residual {err} or invalid observations")
    swap = [0, 1, 2, 3, 5, 4, 6, 7]
    sign = np.array([1, 1, -1, -1, 1, 1, 1, 1])
    for name, expected, actual in [
        ("replay", a[0], a[-4]),
        ("exchange", a[0][..., swap, :][..., swap], a[-3]),
        ("reverse", a[0] * sign[:, None] * sign[None, :], a[-2]),
        ("null", np.zeros_like(a[-1, ..., 2:4, :]), a[-1, ..., 2:4, :]),
    ]:
        if not np.array_equal(expected, actual):
            raise ValueError(f"{name} failed, max gap {np.max(abs(expected - actual))}")


@torch.inference_mode()
def run(root, device, smoke=False, batch=4):
    data = list(inputs(root))
    if smoke:
        data = data[:batch]
    folder = root / ("smoke" if smoke else "maps")
    folder.mkdir(exist_ok=False)
    blocks = 2 if smoke else BLOCKS
    variants, masks, steps = map(
        list, zip(*(interventions(v[0], job) for _, job, (v, _, _) in data))
    )
    a = variants[0]
    variants.extend([a] * (-(len(data) + 4) % batch))
    variants.extend(
        [
            a,
            a[[0, 1, 2, 3, 4, 7, 8, 5, 6, 9, 10, 11, 12]],
            a[[0, 2, 1, 4, 3, 5, 6, 7, 8, 9, 10, 11, 12]],
            a[[0, 0, 0, 0, 0, 5, 6, 7, 8, 9, 10, 11, 12]],
        ]
    )
    helpers = scene.ref._install_upstream_modules(scene.UPSTREAM)
    rope = helpers[-1].get_nd_rotary_pos_embed(
        [16, 56, 56], (1, 8, 8), theta=256, use_real=True, device=device
    )
    vec = time_vector(0, device)
    w = scene.weight("img_in.proj.weight", device).reshape(2048, 32)
    b = scene.weight("img_in.proj.bias", device)
    start = time.monotonic()
    states = []

    for i in range(0, len(variants), batch):
        x = torch.from_numpy(np.stack(variants[i : i + batch])).to(device)
        h = F.linear(x.reshape(-1, 64, 32), w, b)
        states.append((h, torch.zeros(len(h), 1, 2048, device=device)))
    records = []
    tap = RotationTap(scene.block_adapter)
    scene.block_adapter = tap
    try:
        for index in range(blocks):
            block = scene.make_block(index, helpers, device)
            tap.install(block)
            fields = []
            errors = []
            for i, (h, txt) in enumerate(states):
                v = vec.expand(len(h), -1)
                y, t = block(
                    h,
                    txt,
                    v,
                    v,
                    freqs_cis=rope,
                    text_mask=None,
                    attn_param={"num_prompts": 1},
                    txt_tokens_per_block=1,
                    prompt_video_boundaries=[0, 64],
                )

                obs, error = tap.measure(h, y, index == 0 and i == 0)
                fields.append(obs)
                errors.append(error)
                states[i] = (y, t)
            del block
            err = float(torch.stack(errors).max().cpu())
            result = torch.cat(fields).cpu().numpy()
            verify(result, err)
            records.append(result[: len(data)])
            print(
                f"Block {index + 1}/{blocks} {time.monotonic() - start:.2f}s",
                flush=True,
            )
    finally:
        scene.block_adapter = tap.original
    for i, (key, _, _) in enumerate(data):
        np.savez(
            folder / (key + ".npz"),
            key=key,
            gram=np.stack([a[i] for a in records]),
            keep=masks[i],
            steps=steps[i],
        )
    print(
        "Exact residual, replay, swap, reverse and null. First SDPA max error",
        tap.check,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    run(args.root, torch.device(args.device), args.smoke)
