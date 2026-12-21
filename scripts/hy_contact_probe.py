"""Single-still, matched virtual contact perturbations in frozen HyNomas."""

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F

import hy_nomas_scene_response as scene
from hy_nomas_scene_rank import time_vector
from hy_pivot_encode import requests
from hy_pivot_probe import Capture, BLOCKS, cosine_map

VIEWS = 5


def cells_xy(xy, shape):
    a = np.array(xy, float)
    if a.shape != shape or not np.all((a >= 0) & (a < 256)):
        raise ValueError("Invalid contact geometry")
    return a


def cuts(z, points, feet, grab):
    """Return [clean, cut A, cut B, sham A, sham B], edited cells and grab.

    Each cut attenuates local contrast relative to transverse neighbors.
    No visible post means a pin-only control with vertical donors.
    """
    if z.shape != (8, 8, 32) or z.dtype != np.float32 or not np.isfinite(z).all():
        raise ValueError("Expected a finite 8 x 8 x 32 encoding")
    pins = cells_xy(points, (2, 2))
    gx, gy = (cells_xy(grab, (2,)) // 32).astype(int)
    click = int(gy * 8 + gx)
    if feet is None:
        xy = pins[:, None, :]
        step = 8
    else:
        rail = cells_xy(feet, (2, 2))
        if np.any(abs(rail[:, 1] - pins[:, 1]) <= abs(rail[:, 0] - pins[:, 0])):
            raise ValueError("Expected mostly vertical posts")
        xy = np.stack(((2 * pins + rail) / 3, (pins + 2 * rail) / 3), 1)
        step = 1
    x, y = (xy // 32).astype(int).transpose(2, 0, 1)
    idx = 8 * y + x
    axis = x if step == 1 else y
    if (
        np.any((axis == 0) | (axis == 7))
        or np.unique(idx).size != idx.size
        or click in idx
    ):
        raise ValueError("Clipped, coincident or non-remote contact")
    flat = z.reshape(64, 32)
    delta = (flat[idx - step] + flat[idx + step]) * 0.5 - flat[idx]
    size = np.linalg.norm(delta, axis=-1, keepdims=True)
    if np.min(size) < 1e-6:
        raise ValueError("No local contrast")
    delta *= 0.5 * size.min(axis=0, keepdims=True) / size
    views = np.repeat(flat[None], VIEWS, axis=0)
    for side in (0, 1):
        views[1 + side, idx[side]] += delta[side]
        views[3 + side, idx[side]] += np.roll(delta[side], 13, axis=-1)
    return views, idx.tolist(), click


def response(x, keep):
    """L2 change in each gated update with a common remote baseline per block."""
    v = x.reshape(-1, VIEWS, 64, x.shape[-1])
    base = v[:, 0]
    power = (base.square().mean(-1) * keep).sum(-1) / keep.sum(-1)
    return (v[:, 1:] - v[:, :1]).square().mean(-1).sqrt() / power.sqrt().clamp_min(
        1e-12
    )[:, None, None]


def manifest(base, root):
    """Strip answer, group, paint and evaluation frames before inference."""
    jobs = {}
    labels = []
    folders = [] if base is None else [base, base / "replication"]
    for folder in [*folders, root / "decoys"]:
        source = requests(folder)
        for row in json.loads((folder / "cases.json").read_text()):
            r = source[row["key"]]
            if r != {"image": row["frames"][0], "grab": row["grab"]}:
                raise ValueError("Source mismatch")
            group = row["group"]
            feet = row.get("feet")
            if group.endswith("_mount"):
                feet = [[x, 9] for x, y in row["points"]]
            if group == "bar":
                group = row["pair"].split("-")[0] + (
                    "_new" if folder == base / "replication" else ""
                )
            z = folder / "encodings" / (Path(r["image"]).stem + ".npy")
            job = dict(
                **r,
                points=row["points"],
                feet=feet,
                latent=str(z.resolve()),
                sha256=hashlib.sha256(z.read_bytes()).hexdigest(),
            )
            key = identity(job)
            if jobs.setdefault(key, job) != job:
                raise ValueError("Request collision")
            labels.append(
                dict(
                    id=row["id"],
                    key=key,
                    group=group,
                    pair=row["pair"],
                    answer=row["answer"],
                )
            )
    for name, obj in (("inputs", dict(sorted(jobs.items()))), ("labels", labels)):
        with (root / (name + ".json")).open("x") as f:
            json.dump(obj, f, indent=2, allow_nan=False)
    print(len(labels), "cases", len(jobs), "unique queries")


def identity(job):
    return hashlib.sha256(json.dumps(job, sort_keys=True).encode()).hexdigest()[:24]


def inputs(root):
    for key, job in json.loads((root / "inputs.json").read_text()).items():
        if set(job) != {
            "image",
            "points",
            "feet",
            "grab",
            "latent",
            "sha256",
        } or key != identity(job):
            raise ValueError("Unexpected input field or changed request")
        z = Path(job["latent"])
        png = Path(job["image"])
        if (
            z.stem != png.stem
            or hashlib.sha256(png.read_bytes()).hexdigest() != png.stem
            or hashlib.sha256(z.read_bytes()).hexdigest() != job["sha256"]
        ):
            raise ValueError("Changed source")
        yield key, job, cuts(np.load(z), job["points"], job["feet"], job["grab"])


class Tap(Capture):
    """Observe the real block. Probability TV includes the text key."""

    def __call__(self, q, k, v, **kwargs):
        out = self.original(q, k, v, **kwargs)
        q, k = [torch.cat(a, 1).transpose(1, 2) for a in (q, k)]
        p = ((q @ k.transpose(-1, -2)) * q.shape[-1] ** -0.5).softmax(-1)
        if self.check is None:
            check = (p @ torch.cat(v, 1).transpose(1, 2)).transpose(1, 2).flatten(2)
            self.check = float((check - out).abs().max().cpu())
            torch.testing.assert_close(check, out, atol=2e-4, rtol=2e-4)
        p = p.reshape(-1, VIEWS, p.shape[1], 65, 65)
        a = p[:, :, :, :64, :64].mean(2)
        self.edges = (a + a.transpose(-1, -2)) * 0.5
        self.tv = 0.5 * (p[:, 1:] - p[:, :1]).abs().sum(-1).mean(2)[:, :, :64]
        return out

    def observe(self, keep, before, after):
        gates = self.mod.chunk(6, -1)
        att = self.proj * gates[2][:, None]
        ffn = self.mlp * gates[5][:, None]
        self.paths = torch.stack(
            (self.edges, cosine_map(ffn).reshape(-1, VIEWS, 64, 64)), 1
        )
        err = (before + att + ffn - after).abs().amax()
        return torch.stack((response(att, keep), response(ffn, keep), self.tv), 1), err


@torch.inference_mode()
def run(root, device, smoke=False, batch=4):
    data = list(inputs(root))
    if smoke:
        data = data[:batch]
    folder = root / ("smoke" if smoke else "maps")
    folder.mkdir(exist_ok=False)
    blocks = 2 if smoke else BLOCKS
    helpers = scene.ref._install_upstream_modules(scene.UPSTREAM)
    rope = helpers[-1].get_nd_rotary_pos_embed(
        [16, 56, 56], (1, 8, 8), theta=256, use_real=True, device=device
    )
    vec = time_vector(0, device)
    w = scene.weight("img_in.proj.weight", device).reshape(2048, 32)
    b = scene.weight("img_in.proj.bias", device)
    start = time.monotonic()
    states = []
    projected = []
    # Last batch contains the first query replayed, then swapped, then a null
    # intervention. All checks are applied again after every block.
    example = data[0][2]
    variants = [row[2] for row in data]
    a, c, j = example
    # Keep Metal matrix shapes fixed when checking byte-exact replay.
    variants.extend([example] * (-(len(variants) + 3) % batch))
    variants.extend(
        [example, (a[[0, 2, 1, 4, 3]], c[::-1], j), (a[[0, 0, 0, 0, 0]], c, j)]
    )
    for i in range(0, len(variants), batch):
        group = variants[i : i + batch]
        x = torch.from_numpy(np.concatenate([g[0] for g in group])).to(device)
        mask = np.ones((len(group), 64), bool)
        for k, (_, sites, grab) in enumerate(group):
            mask[k, np.ravel(sites)] = False
        h = F.linear(x, w, b)
        u = h.reshape(len(group), VIEWS, -1)
        projected.append(
            torch.linalg.vector_norm(u[:, 1:] - u[:, :1], dim=-1).cpu().numpy()
        )
        states.append(
            (
                h,
                torch.zeros(len(h), 1, 2048, device=device),
                torch.from_numpy(mask).to(device),
            )
        )
    projected = np.concatenate(projected)
    records = []
    paths = []
    tap = Tap(scene.block_adapter)
    scene.block_adapter = tap
    try:
        for index in range(blocks):
            block = scene.make_block(index, helpers, device)
            tap.install(block)
            fields = []
            errors = []
            for i, (h, txt, mask) in enumerate(states):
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
                field, error = tap.observe(mask, h, y)
                if index == 0:
                    paths.append(tap.paths.clone())
                else:
                    paths[i].add_(tap.paths)
                fields.append(field)
                errors.append(error)
                states[i] = (y, t, mask)
            del block
            err = float(torch.stack(errors).max().cpu())
            result = torch.cat(fields).cpu().numpy()
            if err != 0 or not np.isfinite(result).all() or result[-1].any():
                raise ValueError(
                    f"Bad residual, null control or nonfinite output at block {index}: {err}"
                )
            if (
                result[0].tobytes() != result[-3].tobytes()
                or result[0].tobytes() != result[-2][:, [1, 0, 3, 2]].tobytes()
            ):
                diffs = [
                    np.max(abs(result[0] - v), axis=(1, 2))
                    for v in (result[-3], result[-2][:, [1, 0, 3, 2]])
                ]
                raise ValueError(f"Replay/swap failed at block {index}: {diffs}")
            records.append(result[: len(data)])
            print(
                f"Block {index + 1}/{blocks} {time.monotonic() - start:.2f}s",
                flush=True,
            )
    finally:
        scene.block_adapter = tap.original
    affinities = (torch.cat(paths) / blocks).cpu().numpy()
    if (
        not np.isfinite(affinities).all()
        or affinities[0].tobytes() != affinities[-3].tobytes()
        or affinities[0].tobytes() != affinities[-2][:, [0, 2, 1, 4, 3]].tobytes()
        or not (affinities[-1] == affinities[-1, :, :1]).all()
    ):
        raise ValueError("Bad affinity replay, swap or null control")
    for i, (key, job, (views, cells, grab)) in enumerate(data):
        np.savez(
            folder / (key + ".npz"),
            fields=np.stack([r[i] for r in records]),
            projected=projected[i],
            affinity=affinities[i],
            cells=cells,
            grab=grab,
        )
    print(
        "Residual, null, replay and swap exact. First SDPA max error",
        tap.check,
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--device", default="mps")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare", type=Path, metavar="PREVIOUS_PANEL")
    mode.add_argument("--prepare-transfer", action="store_true")
    mode.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.prepare or args.prepare_transfer:
        manifest(args.prepare, args.root)
    else:
        run(args.root, torch.device(args.device), args.smoke)
