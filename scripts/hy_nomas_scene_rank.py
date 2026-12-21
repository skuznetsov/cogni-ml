"""Score rendered motions with the frozen Hy-Nomas segment-causal DiT.

Four source frames and four progressive frames produce two DCAE latent slots.
The second slot is noised and denoised once. This is a conditional reconstruction
proxy with neutral hidden text tokens, not a sampled video or likelihood.
"""

import argparse
import json
from pathlib import Path
import re
import time

import numpy as np
import torch
from PIL import Image

import hy_nomas_scene_response as scene

SIGMA = 0.35
SEED = 31415


def read_cases(root, limit=None):
    rows = json.loads((root / "cases.json").read_text())
    if not isinstance(rows, list) or not rows:
        raise ValueError("cases.json must contain a nonempty list")
    ids = set()
    for row in rows:
        key = row["id"]
        if not isinstance(key, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", key):
            raise ValueError(f"Unsafe case id: {key!r}")
        if key in ids:
            raise ValueError(f"Duplicate case id: {key}")
        ids.add(key)
        if len(row["frames"]) != 4:
            raise ValueError(f"{key}: expected four progressive frames")
        for path in [row["source"], *row["frames"]]:
            if not Path(path).is_file():
                raise ValueError(f"{key}: missing image {path}")
    if limit is not None and limit < 1:
        raise ValueError("--limit must be positive")
    return rows[:limit]


def frame_tensor(row):
    paths = [row["source"]] * 4 + row["frames"]
    frames = []
    for path in paths:
        with Image.open(path) as image:
            if image.size != (512, 512):
                raise ValueError(f"Expected 512x512 image: {path}")
            frames.append(np.asarray(image.convert("RGB")).copy())
    pixels = np.stack(frames).astype(np.float32) / 127.5 - 1
    return torch.from_numpy(pixels).permute(3, 0, 1, 2).unsqueeze(0)


def noise():
    return np.random.default_rng(SEED).standard_normal((16, 16, 32), dtype=np.float32)


def encode_pair(encoder, row, device, history_cache):
    frames = frame_tensor(row).to(device=device, dtype=torch.bfloat16)
    key = row["source"]
    if key not in history_cache:
        # DCAE uses chunk-causal convolutions. Encode the source alone so
        # short chunks cannot let any future pixels affect the history slot.
        history = encoder(frames[:, :, :4])
        if tuple(history.shape) != (1, 32, 1, 16, 16):
            raise ValueError(f"Unexpected DCAE history: {tuple(history.shape)}")
        history_cache[key] = history[0, :, 0].permute(1, 2, 0).float().cpu().numpy()
    z = encoder(frames)
    if tuple(z.shape) != (1, 32, 2, 16, 16):
        raise ValueError(f"Unexpected DCAE output: {tuple(z.shape)}")
    # Upstream DCAEV scaling_factor is 1.0.
    return np.stack(
        (history_cache[key], z[0, :, 1].permute(1, 2, 0).float().cpu().numpy())
    )


class SegmentAttention:
    """Dense equivalent of two segment-causal ranges, including segment text.

    Each layer evaluates history first and retains its K/V. The future reads
    those K/V plus its own. This prevents future information reaching history
    through either image or text tokens at any layer.
    """

    def __init__(self):
        self.history = None
        self.read_history = False

    def __call__(self, q, k, v, **kwargs):
        q, k, v = [torch.cat(x, dim=1).transpose(1, 2) for x in (q, k, v)]
        if self.read_history:
            if self.history is None:
                raise RuntimeError("History must be computed before the future")
            k = torch.cat((self.history[0], k), dim=2)
            v = torch.cat((self.history[1], v), dim=2)
        else:
            self.history = (k, v)
        out = torch.nn.functional.scaled_dot_product_attention(q, k, v)
        return out.transpose(1, 2).contiguous().flatten(2)


def time_vector(t, device):
    timestep = torch.tensor([t], device=device)
    half = 128
    freqs = torch.exp(-np.log(10000) * torch.arange(half, device=device).float() / half)
    phase = timestep[:, None] * freqs
    embed = torch.cat((phase.cos(), phase.sin()), -1)
    return scene.linear(
        torch.nn.functional.silu(scene.linear(embed, "time_in.mlp.0", device)),
        "time_in.mlp.2",
        device,
    )


def swap_history(rows, pairs):
    """Counterfactual negative control. Change only the past, preserving the target."""
    lookup = {
        (r["pair"], r["motion"], r["support"]): data
        for r, data in zip(rows, pairs, strict=True)
    }
    if len(lookup) != len(rows):
        raise ValueError("Duplicate conditions")
    swapped = []
    for r, data in zip(rows, pairs):
        other = {"near": "far", "far": "near"}[r["support"]]
        match = lookup[r["pair"], r["motion"], other]
        if np.array_equal(match[0], data[0]):
            raise ValueError("Unchanged history")
        swapped.append(np.stack((match[0], data[1])))
    return swapped


def run(rows, output, device, batch_size, paired):
    helpers = scene.ref._install_upstream_modules(scene.UPSTREAM)
    with torch.inference_mode():
        print("Encoding source and future frames", flush=True)
        encoder = scene.load_encoder(device)
        history_cache = {}
        pairs = []
        encoding_start = time.monotonic()
        for row in rows:
            pairs.append(encode_pair(encoder, row, device, history_cache))
            print(
                f"Encoded {len(pairs)}/{len(rows)} in {time.monotonic() - encoding_start:.1f}s",
                flush=True,
            )
        if paired:
            pairs += swap_history(rows, pairs)
        replay_at = len(pairs)
        pairs += pairs[:batch_size]
        del encoder
        if device.type == "mps":
            torch.mps.empty_cache()
        eps = noise()
        states = []
        for start in range(0, len(pairs), batch_size):
            pair = np.stack(pairs[start : start + batch_size])
            history = torch.from_numpy(pair[:, 0]).to(device).reshape(-1, 256, 32)
            target = torch.from_numpy(pair[:, 1]).to(device).reshape(-1, 256, 32)
            x = (1 - SIGMA) * target + SIGMA * torch.from_numpy(eps).to(device).reshape(
                1, 256, 32
            )
            w = scene.weight("img_in.proj.weight", device).reshape(2048, 32)
            b = scene.weight("img_in.proj.bias", device)
            h = torch.nn.functional.linear(history, w, b)
            f = torch.nn.functional.linear(x, w, b)
            n = h.shape[0]
            txt = torch.zeros((n, 1, 2048), device=device)
            states.append((h, f, txt, txt.clone(), x))
        del w, b
        vec0, vec1 = time_vector(0, device), time_vector(SIGMA * 1000, device)
        cos, sin = helpers[-1].get_nd_rotary_pos_embed(
            [16, 56, 56], (2, 16, 16), theta=256, use_real=True, device=device
        )
        ropes = [
            (cos[i * 256 : (i + 1) * 256], sin[i * 256 : (i + 1) * 256])
            for i in range(2)
        ]
        attention = SegmentAttention()
        # The shared loader compiles the upstream block with this attention adapter.
        scene.block_adapter = attention
        start_time = time.monotonic()
        for index in range(54):
            block = scene.make_block(index, helpers, device)
            updated = []
            for h, f, ht, ft, x in states:
                attention.read_history = False
                h, ht = block(
                    h,
                    ht,
                    vec0.expand(h.shape[0], -1),
                    vec0.expand(h.shape[0], -1),
                    freqs_cis=ropes[0],
                    text_mask=None,
                )
                attention.read_history = True
                f, ft = block(
                    f,
                    ft,
                    vec1.expand(f.shape[0], -1),
                    vec1.expand(f.shape[0], -1),
                    freqs_cis=ropes[1],
                    text_mask=None,
                )
                attention.history = None
                updated.append((h, f, ht, ft, x))
            states = updated
            del block
            print(
                f"Block {index + 1}/54 {time.monotonic() - start_time:.1f}s", flush=True
            )
        shift, scale = scene.linear(
            torch.nn.functional.silu(vec1), "final_layer.adaLN_modulation.1", device
        ).chunk(2, -1)
        predictions = []
        for _, f, _, _, x in states:
            norm = torch.nn.functional.layer_norm(f, (2048,), eps=1e-6)
            v = scene.linear(
                norm * (1 + scale[:, None]) + shift[:, None],
                "final_layer.linear",
                device,
            )
            prediction = (x - SIGMA * v).reshape(-1, 16, 16, 32).cpu().numpy()
            if not np.isfinite(prediction).all():
                raise ValueError("Nonfinite prediction")
            predictions.extend(prediction)
        for i, pred in enumerate(predictions[replay_at:]):
            if predictions[i].tobytes() != pred.tobytes():
                raise RuntimeError("Prediction replay mismatch")
        print("Exact prediction replays", len(predictions) - replay_at)
        for k, pred in enumerate(predictions[:replay_at]):
            folder = output if k < len(rows) else output.parent / "hy_swapped"
            key = rows[k % len(rows)]["id"]
            np.savez(
                folder / (key + ".npz"),
                target=pairs[k][1],
                prediction=pred,
                history=pairs[k][0],
                seed=SEED,
                sigma=SIGMA,
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument(
        "--limit", type=int, help="Smoke subset without paired history control"
    )
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--device", choices=["mps", "cpu"], default="mps")
    parser.add_argument("--model-root", type=Path, default=scene.MODEL)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    rows = read_cases(args.root, args.limit)
    scene.MODEL = args.model_root
    scene.UPSTREAM = scene.MODEL / "upstream-a31c0fe0bcc4"
    scene.ENCODER = scene.MODEL / "dcae-v-encoder-bf16.safetensors"
    scene.DIT = (
        scene.MODEL
        / "dit-distilled-bac719a8/weights/diffusion_pytorch_model_ema_0_995.safetensors"
    )
    output = args.root / "hy"
    paired = args.limit is None
    for dest in [output, args.root / "hy_swapped"] if paired else [output]:
        dest.mkdir(parents=True, exist_ok=True)
        if any((dest / (row["id"] + ".npz")).exists() for row in rows):
            parser.error(
                "Output already exists. Use a fresh root or move existing outputs."
            )
    run(rows, output, torch.device(args.device), args.batch_size, paired)


if __name__ == "__main__":
    main()
