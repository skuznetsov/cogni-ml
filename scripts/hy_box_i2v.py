"""One photo, one full-duration action, paired five-second HyNomas continuations.

Run the upstream cache-mode blocks with compact MPS SDPA in place of CUDA
communication/attention. Only T0 writes history. No latent drag or motion hint.
"""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn.functional import scaled_dot_product_attention as sdpa

import hy_box_film as film
from hy_box_film import DEVICE, DTYPE, GRID, SHAPE, digest
import hy_nomas_scene_response as scene

CACHE_SIGMA = 0.206897
SEEDS = (9017, 35161, 52489)


def cache_attention(
    q,
    k,
    v,
    *,
    kv_cache,
    cache_valid_len,
    update_cache,
    intra_seg_txt_offsets,
    intra_seg_vid_windows,
    cache_txt,
    text_mask,
    cache_mask,
    sparse_context,
    **_,
):
    """Specialize the cache ranges to one empty T0 and one full T1 action."""
    if not cache_txt or any(
        x is not None for x in (text_mask, cache_mask, sparse_context)
    ):
        raise ValueError("Expected compact dense attention with valid text only")
    n, m = q[0].shape[1], q[1].shape[1]
    q, k, v = [torch.cat(x, dim=1).transpose(1, 2) for x in (q, k, v)]
    # Upstream base._compute_action_video_windows returns None when a single
    # action spans the segment. The caption head also sees the action tail.
    if intra_seg_txt_offsets is not None or intra_seg_vid_windows is not None:
        raise ValueError("Only unmasked, full-duration segments are supported")
    if update_cache:
        if kv_cache or cache_valid_len:
            raise ValueError("Only an action-free photo can initialize history")
        kv_cache.update(k=k, v=v)
    else:
        if not kv_cache or kv_cache["k"].shape[2] != cache_valid_len:
            raise ValueError("Expected complete T0 history")
        k, v = [
            torch.cat((kv_cache[name], new), dim=2)
            for name, new in (("k", k), ("v", v))
        ]
    result = sdpa(q, k, v)
    return result.transpose(1, 2).contiguous().flatten(2).split((n, m), dim=1)


def noise_pair(seed, reference):
    """Match the interactive 120 s CPU noise bank and subsequent T0 cache draw."""
    generator = torch.Generator(device="cpu").manual_seed(seed)
    bank = torch.randn((1, 32, 720, *GRID[1:]), generator=generator, dtype=DTYPE)
    eps = torch.randn((1, 32, *GRID), generator=generator, dtype=DTYPE)
    clean = reference.permute(3, 0, 1, 2).unsqueeze(0)
    noisy = ((1 - CACHE_SIGMA) * clean.float() + CACHE_SIGMA * eps.float()).to(DTYPE)
    return tuple(
        x.permute(0, 2, 3, 4, 1).reshape(1, -1, 32).contiguous()
        for x in (noisy, bank[:, :, GRID[0] : GRID[0] * 2])
    )


def inputs(root):
    captions = json.loads((root / "prompts.json").read_text())
    fixtures = Path(__file__).resolve().parents[1] / "spec/fixtures/hy_box_i2v"
    if not any(
        captions == json.loads((fixtures / name).read_text())
        for name in ("prompts.json", "motion-first.json", "marked.json")
    ):
        raise ValueError("This probe only supports the fixed single-action fixtures")
    pair, changed = film.read_text(root)

    def meta(key):
        return json.loads((root / f"{key}.text.json").read_text())

    for key in ("reference", "head"):
        record = meta(key)
        if (
            digest((root / f"{key}.text.npy").read_bytes()) != record["array_sha256"]
            or digest(captions[key].encode()) != record["prompt_sha256"]
            or record["state"] != 26
            or record["final_norm"]
            or record["crop_start"] != 108
        ):
            raise ValueError("Bad reference conditioning")
    text0 = np.load(root / "reference.text.npy", allow_pickle=False)
    if (
        text0.shape != (sum(meta("reference")["attention_mask"]) - 108, 3584)
        or not np.isfinite(text0).all()
        or text0.dtype != np.float32
    ):
        raise ValueError("Bad T0 caption")
    start = (
        int(
            np.flatnonzero(
                np.array(meta("left")["token_ids"]) != meta("head")["token_ids"]
            )[0]
        )
        - 108
    )
    if not 0 < start < changed < pair.shape[1]:
        raise ValueError("Direction must fall inside action")
    source = json.loads((root / "reference.json").read_text())
    z = np.load(root / "reference.npy", allow_pickle=False)
    if (
        z.shape != SHAPE
        or z.dtype != np.float32
        or not np.isfinite(z).all()
        or digest(z.tobytes()) != source["reference_sha256"]
        or digest((root / "cube.png").read_bytes()) != source["image_sha256"]
    ):
        raise ValueError("Reference image or encoding mismatch")
    return (
        torch.from_numpy(z),
        [torch.from_numpy(x[None]).to(DEVICE, DTYPE) for x in (text0, *pair)],
        start,
        changed,
    )


def tensor_hash(t):
    return digest(t.float().cpu().numpy().tobytes())


def caption_schedule(caption, steps):
    if isinstance(caption, str):
        caption = (caption,) * steps
    if len(caption) != steps or any(c not in ("left", "right") for c in caption):
        raise ValueError("Expected one direction per Euler step")
    return tuple(caption)


@torch.inference_mode()
def run(root, seeds, *, output=None, probe=None, prefix_steps=None):
    if prefix_steps is not None and (probe is None or not 1 <= prefix_steps < 8):
        raise ValueError("A prefix is only for partial probe replays")
    ref, texts, first, changed = inputs(root)
    print(
        "valid T0/T1, action start, direction token",
        *[t.shape[1] for t in texts[:2]],
        first,
        changed,
        flush=True,
    )
    helpers, rope0, refiner, time_in, patch, head = film.prelude()
    rope1 = tuple(
        x.to(DEVICE)
        for x in helpers[-1].get_rotary_pos_embed_with_offset(
            GRID, GRID[0], 2048, 16, [16, 56, 56], 256
        )
    )
    u = torch.linspace(1, 0, 9)
    schedule = 5 * u / (1 + 4 * u)
    blocks = []
    t0 = time.monotonic()
    for seed in seeds:
        dest = (output or root) / f"seed{seed}"
        dest.mkdir()
        cache = [{} for _ in range(54)]
        noisy, noise = noise_pair(seed, ref)
        history = noisy.to(DEVICE)
        initial = noise.to(DEVICE)
        receipt = dict(
            seed=seed,
            source=tensor_hash(ref),
            history=tensor_hash(noisy),
            noise=tensor_hash(noise),
            sigmas=schedule.tolist(),
            cache_sigma=CACHE_SIGMA,
            full_segment_attention=True,
            first_action=first,
            changed_token=changed,
            torch=torch.__version__,
            arms={},
        )

        plan = probe.start(seed, dest, receipt) if probe is not None else None
        captions = dict(zip(("left", "right"), texts[1:], strict=True))

        def forward(x, caption, sigma, write):
            t = torch.full(
                (1,), float(sigma * 1000), device=DEVICE, dtype=torch.float32
            )
            vec = time_in(t)
            txt = refiner(
                caption,
                t,
                torch.ones(caption.shape[:2], device=DEVICE, dtype=torch.bool),
            )
            img = patch.forward_flat(x)
            n = img.shape[1]

            def advance(i, img, txt):
                return blocks[i].forward_with_cache(
                    img,
                    txt,
                    vec,
                    vec,
                    freqs_cis=rope0 if write else rope1,
                    kv_cache=cache[i],
                    cache_valid_len=0 if write else n + texts[0].shape[1],
                    update_cache=write,
                    intra_seg_txt_offsets=None,
                    intra_seg_vid_windows=None,
                    intra_seg_tokens_per_frame=GRID[1] * GRID[2],
                )

            for i in range(54):
                if i == len(blocks):
                    block = scene.make_block(i, helpers, torch.device(DEVICE)).to(DTYPE)
                    # Each extracted upstream class has a private namespace.
                    block.forward_with_cache.__globals__[
                        "causal_attention_with_cache_mp"
                    ] = cache_attention
                    blocks.append(block)
                if not write and probe is not None:
                    probe.before(blocks[i])
                img, txt = advance(i, img, txt)
                if not write and probe is not None:
                    img = probe.after(i, img, vec, head, txt, advance)
                if write and i in (0, 17, 35, 53):
                    torch.mps.synchronize()
                    print(
                        seed, "T0 block", i, round(time.monotonic() - t0, 2), flush=True
                    )
            if not write:
                return head(img, vec).float()

        with torch.autocast(device_type=DEVICE, dtype=DTYPE, cache_enabled=False):
            forward(history, texts[0], CACHE_SIGMA, True)
            prepare = getattr(probe, "prepare", None)
            if prepare is not None:
                # Explore T1 with a read-only T0 cache before running the arms.
                prepare(forward, captions, initial)
            for name, caption in (plan or {k: k for k in captions}).items():
                commands = caption_schedule(caption, len(schedule) - 1)
                x = initial.clone()
                arm = dict(noise=tensor_hash(x), steps=[])
                if not isinstance(caption, str):
                    arm["commands"] = commands
                if arm["noise"] != receipt["noise"]:
                    raise ValueError("Paired noise mismatch")
                for step, (s, end) in enumerate(
                    zip(schedule[:-1], schedule[1:], strict=True), 1
                ):
                    tic = time.monotonic()
                    txt = captions[commands[step - 1]]
                    if probe is not None:
                        probe.begin(name, step, x, float(s))
                    velocity = forward(x, txt, s, False)
                    x = (x.float() + float(end - s) * velocity).to(DTYPE)
                    torch.mps.synchronize()
                    elapsed = time.monotonic() - tic
                    arm["steps"].append(dict(seconds=elapsed, sha256=tensor_hash(x)))
                    if probe is not None:
                        probe.end(velocity, arm["steps"][-1]["sha256"])
                    print(
                        seed,
                        name,
                        step,
                        round(elapsed, 2),
                        round(time.monotonic() - t0, 2),
                        flush=True,
                    )
                    if step == prefix_steps:
                        break
                if prefix_steps is None:
                    arm["sha256"] = film.write_array(
                        dest / f"{name}.npy", x.reshape(SHAPE)
                    )
                else:
                    arm["prefix_steps"] = prefix_steps
                receipt["arms"][name] = arm
            # A diagnostic may now replace T0 without affecting any sampled arm.
            # Each new history must fill a completely empty cache.
            after_arms = getattr(probe, "after_arms", None)
            if after_arms is not None:

                def query(x, command, sigma, new_history=None):
                    if new_history is not None:
                        for entry in cache:
                            entry.clear()
                        forward(new_history.to(DEVICE), texts[0], CACHE_SIGMA, True)
                    forward(x, captions[command], sigma, False)

                after_arms(query)
        # Identical outputs are a legitimate negative result. Keep both arms.
        (dest / "run.json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    args = p.parse_args()
    run(args.root, args.seeds)
