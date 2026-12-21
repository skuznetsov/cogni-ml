"""Observe single-still HyNomas queries and keys before and after rotary positions."""

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F

import hy_nomas_scene_response as scene
from hy_contact_probe import inputs
from hy_drag_probe import Tap
from hy_nomas_scene_rank import time_vector
from hy_pivot_encode import requests
from hy_pivot_probe import BLOCKS
from hy_pivot_score import weights

HEADS = 16
DEPTH = 128
STATIONS = 5


def locations(job):
    """Two post trajectories, then the grab. Duplicate the pin when no post exists."""
    pins = np.array(job["points"])
    feet = pins if job["feet"] is None else np.array(job["feet"])
    sites = np.linspace(pins, feet, STATIONS, axis=1).reshape(-1, 2)
    return weights(np.vstack((sites, job["grab"])))


def records(root, types, *, inserts=False):
    if types and inserts:
        raise ValueError("Conflicting site contracts")
    if not (types or inserts):
        for key, job, (v, _, _) in inputs(root):
            yield key, v[0], locations(job)
        return
    sites = json.loads((root / "sites.json").read_text())
    jobs = requests(root)
    if jobs.keys() != sites.keys():
        raise ValueError("Missing or extra sampling sites")
    for key, job in jobs.items():
        path = root / "encodings" / (Path(job["image"]).stem + ".npy")
        z = np.load(path)
        if z.shape != (8, 8, 32) or z.dtype != np.float32 or not np.isfinite(z).all():
            raise ValueError("Expected a single finite DCAE-V slot")
        if inserts:
            if np.shape(sites[key]) != (5, 2) or sites[key][0] != job["grab"]:
                raise ValueError("Expected five insert sites starting at the grab")
            yield key, z.reshape(64, 32), weights(sites[key])
            continue
        if np.shape(sites[key]) != (2, 2):
            raise ValueError("Expected two extra points")
        yield (
            key,
            z.reshape(64, 32),
            weights([job["grab"], [127.5, 127.5], *sites[key]]),
        )


def signature(key, x, w):
    return hashlib.sha256(key.encode() + x.tobytes() + w.tobytes()).hexdigest()


def sample(x, w):
    """Bilinear sample of spatially centered descriptors, no label-dependent input."""
    a = x.flatten(2)
    return w @ (a - a.mean(1, keepdim=True))


def directional(q, k, w):
    """Bilinearly interpolate both ends of the actual per-head pre-softmax logits."""

    def pick(a):
        return (w[:, [0, STATIONS, -1]] @ a.flatten(2)).reshape(len(a), 3, HEADS, DEPTH)

    q, k = pick(q), pick(k)
    return (
        torch.stack(((q[:, 2:] * k[:, :2]).sum(-1), (k[:, 2:] * q[:, :2]).sum(-1)), 1)
        / DEPTH**0.5
    )


def joint_logits(q, k, w):
    """Interpolate uncentered image logits at all ordered pairs of insert sites."""

    def pick(x):
        return (w @ x.flatten(2)).reshape(len(x), w.shape[1], HEADS, DEPTH)

    return (pick(q)[:, :, None] * pick(k)[:, None, :]).sum(-1) / DEPTH**0.5


class ReadQK(Tap):
    def install(self, block):
        super().install(block)

        def save_h(module, args, output):
            self.h = args[0]

        def save_q(module, args, output):
            self.q = output

        def save_k(module, args, output):
            self.k = output

        block.img_attn_q.register_forward_hook(save_h)
        block.img_attn_q_norm.register_forward_hook(save_q)
        block.img_attn_k_norm.register_forward_hook(save_k)

    def __call__(self, q, k, v, **kwargs):
        self.qpos, self.kpos = q[0], k[0]
        return super().__call__(q, k, v, **kwargs)

    def measure(self, before, after, w, rotary, rope, check):
        gates = self.mod.chunk(6, -1)
        actual = before + self.proj * gates[2][:, None] + self.mlp * gates[5][:, None]
        errors = [(actual - after).abs().amax()]
        if check:
            q, k = rotary(self.q, self.k, rope, head_first=False)
            errors.extend(((q - self.qpos).abs().amax(), (k - self.kpos).abs().amax()))
        obs = {k: sample(getattr(self, k), w) for k in ("q", "k", "h")}
        if w.shape[1] == 2 * STATIONS + 1:
            obs["edges"] = directional(self.qpos, self.kpos, w)
        elif w.shape[1] == 5:
            obs["logits"] = joint_logits(self.qpos, self.kpos, w)
        return obs, torch.stack(errors).max()


def verify(arrays, n, error):
    if error != 0:
        raise ValueError(f"RoPE or residual error {error}")
    for key, x in arrays.items():
        if not np.isfinite(x).all() or not np.array_equal(x[0], x[n]):
            raise ValueError(f"Invalid {key} or replay mismatch")


@torch.inference_mode()
def run(root, device, types=False, smoke=False, batch=16, *, inserts=False):
    data = list(records(root, types, inserts=inserts))
    if smoke:
        data = data[:batch]
    folder = root / ("smoke" if smoke else "maps")
    folder.mkdir(exist_ok=False)
    n = len(data)
    blocks = 2 if smoke else BLOCKS
    sig = [signature(*r) for r in data]
    data.extend([data[0]] * (batch - n % batch))
    helpers = scene.ref._install_upstream_modules(scene.UPSTREAM)
    rope = helpers[-1].get_nd_rotary_pos_embed(
        [16, 56, 56], (1, 8, 8), theta=256, use_real=True, device=device
    )
    vec = time_vector(0, device)
    proj = scene.weight("img_in.proj.weight", device).reshape(2048, 32)
    bias = scene.weight("img_in.proj.bias", device)
    start = time.monotonic()
    states = []
    for i in range(0, len(data), batch):
        _, latents, points = zip(*data[i : i + batch])
        x = torch.from_numpy(np.stack(latents)).to(device)
        w = torch.from_numpy(np.stack(points)).float().to(device)
        h = F.linear(x, proj, bias)
        states.append((h, torch.zeros(len(h), 1, 2048, device=device), w))
    tap = ReadQK(scene.block_adapter)
    scene.block_adapter = tap
    try:
        for index in range(blocks):
            block = scene.make_block(index, helpers, device)
            tap.install(block)
            out = []
            errors = []
            for i, (h, txt, w) in enumerate(states):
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
                obs, err = tap.measure(
                    h, y, w, helpers[-1].apply_rotary_emb, rope, i == 0
                )
                out.append(obs)
                errors.append(err)
                states[i] = (y, t, w)
            del block
            arrays = {k: torch.cat([o[k] for o in out]).cpu().numpy() for k in out[0]}
            verify(arrays, n, float(torch.stack(errors).max().cpu()))
            np.savez(
                folder / f"{index:02d}.npz",
                signature=sig,
                block=index,
                **{k: x[:n] for k, x in arrays.items()},
            )
            print(
                f"Block {index + 1}/{blocks} {time.monotonic() - start:.2f}s",
                flush=True,
            )
    finally:
        scene.block_adapter = tap.original
    print(
        f"Exact residual, RoPE replay and repeated query on {blocks} blocks. First SDPA max error {tap.check}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--device", default="mps")
    panel = parser.add_mutually_exclusive_group()
    panel.add_argument("--types", action="store_true")
    panel.add_argument("--inserts", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    run(
        args.root,
        torch.device(args.device),
        args.types,
        args.smoke,
        inserts=args.inserts,
    )
