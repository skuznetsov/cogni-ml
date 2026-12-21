"""Frozen single-frame HyNomas attention and FFN probes. No answer or candidate inputs."""

import argparse
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F

import hy_nomas_scene_response as scene
from hy_nomas_scene_rank import time_vector
from hy_pivot_encode import requests

BLOCKS = 54
VIEWS = 5


def interventions(z, grab):
    """Base frame and two centered finite differences at one spatial token."""
    n = z.shape[0]
    if (
        z.shape != (n, n, 32)
        or not np.isfinite(z).all()
        or not np.all((np.array(grab) >= 0) & (np.array(grab) < 256))
    ):
        raise ValueError("Expected a square latent and in-frame click")
    x, y = np.floor(np.asarray(grab) * n / 256).astype(int)
    j = y * n + x
    views = np.repeat(z.reshape(1, n * n, 32), VIEWS, axis=0)
    for a, ax in ((1, 1), (3, 0)):
        delta = 0.15 * np.gradient(z, axis=ax)[y, x]
        views[a, j] += delta
        views[a + 1, j] -= delta
    return views, j


def reciprocal(q, k):
    """Post-RoPE image edges, excluding text only AFTER the softmax."""
    a = (
        ((q @ k.transpose(-1, -2)) * (q.shape[-1] ** -0.5))
        .softmax(-1)
        .mean(1)[:, :-1, :-1]
    )
    return (a + a.transpose(1, 2)) * 0.5


def cosine_map(z):
    z = F.normalize(z - z.mean(dim=1, keepdim=True), dim=-1)
    return z @ z.transpose(1, 2)


def influence(delta, clicks):
    """Odd response of each gated update. Normalize without the injected token."""
    d = delta[:, 1::2] - delta[:, 2::2]
    strength = d.square().sum(dim=(1, 3)).sqrt()
    keep = (
        torch.arange(strength.shape[1], device=delta.device)[None, :] != clicks[:, None]
    )
    strength = strength * keep
    return (
        strength
        * (strength.shape[-1] - 1)
        / strength.sum(1, keepdim=True).clamp_min(1e-20)
    )


class Capture:
    """Use the production block adapter and observe its arguments without editing it."""

    def __init__(self, original):
        self.original = original
        self.check = None

    def __call__(self, q, k, v, **kwargs):
        result = self.original(q, k, v, **kwargs)
        q, k, v = [torch.cat(parts, 1)[::VIEWS].transpose(1, 2) for parts in (q, k, v)]
        self.edges = reciprocal(q, k)
        if self.check is None:
            prob = ((q @ k.transpose(-1, -2)) * q.shape[-1] ** -0.5).softmax(-1)
            check = (prob @ v).transpose(1, 2).flatten(2)
            self.check = float((check - result[::VIEWS]).abs().max().cpu())
            torch.testing.assert_close(check, result[::VIEWS], atol=2e-4, rtol=2e-4)
        return result

    def install(self, block):
        def observe(name):
            def save(module, inputs, output):
                setattr(self, name, output)

            return save

        block.img_mod.register_forward_hook(observe("mod"))
        block.img_attn_proj.register_forward_hook(observe("proj"))
        block.img_mlp.register_forward_hook(observe("mlp"))

    def read(self, clicks, before, after):
        gates = self.mod.chunk(6, dim=-1)
        att = self.proj * gates[2][:, None]
        ffn = self.mlp * gates[5][:, None]
        residual_error = (before + att + ffn - after).abs().amax()

        def split(t):
            return t.reshape(len(clicks), VIEWS, *t.shape[1:])

        def picked(m):
            return torch.gather(
                m, 1, clicks[:, None, None].expand(-1, 1, m.shape[-1])
            ).squeeze(1)

        self.similarity = cosine_map(ffn[::VIEWS])
        out = dict(
            attention=picked(self.edges),
            ffn=picked(self.similarity),
            att_response=influence(split(att), clicks),
            ffn_response=influence(split(ffn), clicks),
            state_response=influence(split(after), clicks),
        )
        return out, residual_error


def sources(root):
    for key, row in requests(root).items():
        path = root / "encodings" / (Path(row["image"]).stem + ".npy")
        yield key, np.load(path), row["grab"]


@torch.inference_mode()
def run(rows, out, device, batch=4, blocks=BLOCKS):
    """Batch isolated stills, never frames in temporal order."""
    out.mkdir(exist_ok=False, parents=True)
    if not rows or not 1 <= blocks <= BLOCKS or not 1 <= batch <= len(rows):
        raise ValueError("Invalid probe size")
    keys = [r[0] for r in rows]
    if len(keys) != len(set(keys)):
        raise ValueError("Duplicate request")
    n = rows[0][1].shape[0]
    helpers = scene.ref._install_upstream_modules(scene.UPSTREAM)
    rope = helpers[-1].get_nd_rotary_pos_embed(
        [16, 56, 56], (1, n, n), theta=256, use_real=True, device=device
    )
    vec = time_vector(0, device)
    w = scene.weight("img_in.proj.weight", device).reshape(2048, 32)
    b = scene.weight("img_in.proj.bias", device)
    start = time.monotonic()
    groups = [rows[i : i + batch] for i in range(0, len(rows), batch)] + [rows[:batch]]
    states = []
    for group in groups:
        views, indices = zip(*(interventions(z, g) for _, z, g in group))
        x = torch.from_numpy(np.concatenate(views)).to(device)
        h = F.linear(x, w, b)
        txt = torch.zeros((h.shape[0], 1, 2048), device=device)
        states.append((h, txt, torch.tensor(indices, device=device, dtype=torch.long)))
    records = []
    affinities = None
    tap = Capture(scene.block_adapter)
    # make_block binds the module-level adapter into the upstream AST namespace.
    scene.block_adapter = tap
    try:
        for index in range(blocks):
            block = scene.make_block(index, helpers, device)
            tap.install(block)
            updated = []
            maps = []
            errors = []
            matrices = []
            for h, txt, clicks in states:
                v = vec.expand(h.shape[0], -1)
                y, t = block(
                    h,
                    txt,
                    v,
                    v,
                    freqs_cis=rope,
                    text_mask=None,
                    attn_param={"num_prompts": 1},
                    txt_tokens_per_block=1,
                    prompt_video_boundaries=[0, n * n],
                )
                fields, error = tap.read(clicks, h, y)
                errors.append(error)
                matrices.append(torch.stack((tap.edges, tap.similarity), dim=1))
                maps.append(fields)
                updated.append((y, t, clicks))
            states = updated
            del block
            error = float(torch.stack(errors).max().cpu())
            if error != 0:
                raise ValueError(f"Gated residual mismatch {error}")
            packed = {k: torch.cat([d[k] for d in maps]).cpu().numpy() for k in maps[0]}
            for k, x in packed.items():
                if (
                    not np.isfinite(x).all()
                    or x[:batch].tobytes() != x[-batch:].tobytes()
                ):
                    raise ValueError(
                        f"Nonfinite or mismatched replay at {index} in {k}"
                    )
            a = torch.cat(matrices).cpu().numpy()
            if not np.isfinite(a).all() or a[:batch].tobytes() != a[-batch:].tobytes():
                raise ValueError("Invalid affinity matrix replay")
            if affinities is None:
                affinities = np.zeros_like(a, dtype=np.float64)
            affinities += a
            records.append(packed)
            print(
                f"Block {index + 1}/{blocks} {time.monotonic() - start:.2f}s",
                flush=True,
            )
    finally:
        scene.block_adapter = tap.original
    for i, key in enumerate(keys):
        np.savez(
            out / (key + ".npz"),
            affinity=affinities[i] / blocks,
            **{k: np.stack([r[k][i] for r in records]) for k in records[0]},
        )
    print(
        "Residual exact, repeated maps exact",
        batch,
        "first explicit SDPA max error",
        tap.check,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--device", default="mps")
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    if args.smoke:
        from itertools import islice

        rows = list(islice(sources(args.root), 2))
        run(rows, args.root / "smoke", torch.device(args.device), batch=2, blocks=2)
    else:
        run(list(sources(args.root)), args.root / "maps", torch.device(args.device))
