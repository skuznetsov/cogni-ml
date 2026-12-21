"""Probe contact × virtual drag interactions in frozen single-still HyNomas."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F

import hy_nomas_scene_response as scene
from hy_contact_probe import inputs
from hy_nomas_scene_rank import time_vector
from hy_pivot_probe import BLOCKS, Capture

CUT = 3.0
DRAG = 0.75


def prepare(previous, root):
    """Reuse the exact two previous panels, keeping answers out of inference."""
    jobs, labels = {}, []
    for folder in (previous / "transfer", previous):
        for key, job, _ in inputs(folder):
            if jobs.setdefault(key, job) != job:
                raise ValueError("Inconsistent request")
        labels.extend(json.loads((folder / "labels.json").read_text()))
    if {r["key"] for r in labels} != set(jobs) or len({r["id"] for r in labels}) != len(
        labels
    ):
        raise ValueError("Invalid coverage or repeated case id")
    root.mkdir(parents=True, exist_ok=True)
    for name, obj in (("inputs", jobs), ("labels", labels)):
        with (root / (name + ".json")).open("x") as f:
            json.dump(obj, f, indent=2, allow_nan=False)
    print(len(labels), "cases", len(jobs), "unique queries")


def factorial(views, cells, grab, source=None):
    """Treatment × axis × sign × site × channel. Source overrides directions only."""
    base = views[0]
    ref = base if source is None else source
    sites = np.asarray(cells)
    step = 1 if sites.shape == (2, 2) else 8
    if sites.shape not in ((2, 2), (2, 1)) or grab in sites:
        raise ValueError("Bad or overlapping contact geometry")
    diff = (ref[sites - step] + ref[sites + step]) * 0.5 - ref[sites]
    size = np.linalg.norm(diff, axis=-1, keepdims=True)
    if not np.all(size >= CUT):
        raise ValueError("Cut would exceed local contrast")
    diff *= CUT / size
    cut = np.repeat(base[None], 5, axis=0)
    for side in range(2):
        cut[1 + side, sites[side]] += diff[side]
        cut[3 + side, sites[side]] += np.roll(diff[side], 13, axis=-1)
    z = ref.reshape(8, 8, 32)
    grad = -np.stack([np.gradient(z, axis=ax)[divmod(grab, 8)] for ax in (1, 0)])
    size = np.linalg.norm(grad, axis=-1, keepdims=True)
    if not np.all(size >= DRAG):
        raise ValueError("Drag would exceed local gradient")
    grad *= DRAG / size
    a = np.broadcast_to(cut[:, None, None], (5, 2, 2, 64, 32)).copy()
    a[:, :, :, grab] = base[grab] + np.stack((grad, -grad), axis=1)
    return a


def remote(cells, grab):
    mask = np.ones(64, bool)
    mask[np.ravel(cells)] = False
    mask[grab] = False
    return mask


def interaction(x, keep):
    """Subtract signed drag responses before taking their magnitudes.

    Retain scale and the projection along the clean drag for diagnostics.
    """
    v = x.reshape(-1, 5, 2, 2, 64, x.shape[-1])
    d = (v[:, :, :, 0] - v[:, :, :, 1]) * 0.5
    delta = d[:, 1:] - d[:, :1]
    n = 2 * keep.sum(-1)
    energy = (d[:, 0].square().mean(-1) * keep[:, None, :]).sum((1, 2))
    scale = (energy / n).sqrt()
    fields = (
        delta.square().mean(-1).sqrt() / scale.clamp_min(1e-12)[:, None, None, None]
    )
    along = ((delta * d[:, :1]).mean(-1) * keep[:, None, None, :]).sum(
        (2, 3)
    ) / energy.clamp_min(1e-24)[:, None]
    return fields, scale, along


class Tap(Capture):
    def __call__(self, q, k, v, **kwargs):
        out = self.original(q, k, v, **kwargs)
        if self.check is None:
            q, k, v = [torch.cat(a, 1).transpose(1, 2) for a in (q, k, v)]
            p = ((q @ k.transpose(-1, -2)) * q.shape[-1] ** -0.5).softmax(-1)
            check = (p @ v).transpose(1, 2).flatten(2)
            self.check = float((check - out).abs().max().cpu())
            torch.testing.assert_close(check, out, atol=2e-4, rtol=2e-4)
        return out

    def observe(self, keep, before, after):
        gates = self.mod.chunk(6, -1)
        att = self.proj * gates[2][:, None]
        ffn = self.mlp * gates[5][:, None]
        err = (before + att + ffn - after).abs().amax()
        observations = zip(interaction(att, keep), interaction(ffn, keep))
        return [torch.stack(parts, 1) for parts in observations], err


def verify(fields, scale, along, err):
    if err != 0 or not np.all(scale[:-1] > 1e-12) or scale[-1].any():
        raise ValueError(f"Residual {err} or invalid clean drag")
    if not all(np.isfinite(a).all() for a in (fields, scale, along)):
        raise ValueError("Nonfinite response")
    for a in (fields, along):
        if a[-2:].any():
            raise ValueError("Nonzero effect without cut or drag")
        if (
            a[0].tobytes() != a[-4].tobytes()
            or a[0].tobytes() != a[-3][:, [1, 0, 3, 2]].tobytes()
        ):
            raise ValueError("Replay or exchange failed")


@torch.inference_mode()
def run(root, device, smoke=False, batch=4, donors=None):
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

    lookup = {k: obs for k, _, obs in data}
    variants = []
    for key, _, (v, c, j) in data:
        source = None
        if donors is not None:
            other, sites, grab = lookup[donors[key]]
            if sites != c or grab != j:
                raise ValueError("Mismatched reference geometry")
            source = other[0]
        variants.append((factorial(v, c, j, source), remote(c, j)))
    a, m = variants[0]
    variants.extend([variants[0]] * (-(len(data) + 4) % batch))
    # Same Metal matrix shapes for independent replay, exchange and two nulls.
    variants.extend(
        [(a, m), (a[[0, 2, 1, 4, 3]], m), (a[[0] * 5], m), (a[:, :, [0, 0]], m)]
    )
    for i in range(0, len(variants), batch):
        group = variants[i : i + batch]
        x, mask = [torch.from_numpy(np.stack(part)).to(device) for part in zip(*group)]
        h = F.linear(x.reshape(-1, 64, 32), w, b)
        states.append((h, torch.zeros(len(h), 1, 2048, device=device), mask))
    records = []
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

                obs, error = tap.observe(mask, h, y)
                fields.append(obs)
                errors.append(error)
                states[i] = (y, t, mask)
            del block
            err = float(torch.stack(errors).max().cpu())
            result = [torch.cat(part).cpu().numpy() for part in zip(*fields)]
            verify(*result, err)
            records.append([a[: len(data)] for a in result])
            print(
                f"Block {index + 1}/{blocks} {time.monotonic() - start:.2f}s",
                flush=True,
            )
    finally:
        scene.block_adapter = tap.original
    fields, scale, along = [np.stack(items) for items in zip(*records)]
    for i, (key, _, (_, cells, grab)) in enumerate(data):
        np.savez(
            folder / (key + ".npz"),
            fields=fields[:, i],
            scale=scale[:, i],
            along=along[:, i],
            cells=cells,
            grab=grab,
        )
    print(
        "Residual, null cut, null drag, replay and swap exact. First SDPA max error",
        tap.check,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--device", default="mps")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare", type=Path, metavar="PREVIOUS_PANEL")

    mode.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.prepare:
        prepare(args.prepare, args.root)
    else:
        run(args.root, torch.device(args.device), args.smoke)
